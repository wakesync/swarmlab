"""Layer 3: thin CLI entrypoint for SwarmLab."""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import re
import secrets
import shlex
import sqlite3
import stat
import sys
import tempfile
from collections.abc import Generator, Sequence
from contextlib import contextmanager, suppress
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import IO, TYPE_CHECKING, cast

from pydantic import ValidationError

from swarmlab import __version__
from swarmlab.adapters import (
    FlashProveAdapterError,
    build_flashprove_cpu_verifier_problem,
    extract_cpu_verifier_baseline,
    parse_flashprove_results_yaml,
    verify_problem_lock,
)
from swarmlab.adapters.flashprove import MAX_RESULTS_BYTES
from swarmlab.contracts import (
    Attempt,
    EvidenceLevel,
    FrontierDeterminismError,
    LedgerError,
    LedgerStore,
    MetricDirection,
    ModelInfo,
    ProblemSpec,
    SandboxKind,
    TaskStatus,
    ToolStep,
    TrajectoryRecord,
    Verdict,
    VerificationReceipt,
    canonical_sha256,
    check_ledger_invariants,
    compute_attempt_id,
    compute_frontier,
    compute_marginal_delta,
    compute_receipt_id,
    sha256_text,
    validate_lineage,
    verify_frontier_determinism,
)
from swarmlab.contracts.ledger_db import LedgerUnavailableError
from swarmlab.contracts.ledger_import import export_ledger
from swarmlab.contracts.work_ticket import (
    WorkTicket,
    decode_ticket,
    lint_payloads,
    load_ticket_payloads,
    parse_open_pr_files,
)
from swarmlab.harness import (
    ExternalCommandAdapter,
    ModelAdapterError,
    TaskBoard,
    TaskBoardError,
    TrajectoryExporter,
    build_research_prompt,
    build_trajectory,
)
from swarmlab.harness.scrub import scrub_text
from swarmlab.sandbox import (
    AntiVacuityConfig,
    DockerBackend,
    ExecutionBackend,
    LocalProcessBackend,
    check_static_anti_vacuity,
    inspect_unified_diff,
    verify_attempt,
    verify_receipt_integrity,
)
from swarmlab.sandbox.scan import ScanError, bounded
from swarmlab.sandbox.storage_hygiene import (
    DEFAULT_CRITICAL_PCT,
    DEFAULT_HOST_MIN_AGE_S,
    DEFAULT_WARNING_PCT,
    HOST_SCRATCH_RULES,
    Watermarks,
    probe_lvm_thin_pool,
    probe_storage,
    sweep_stale_artifacts,
    validate_sweep,
)
from swarmlab.telemetry import (
    BundleVerificationError,
    DetailLevel,
    OpenSwarmImportError,
    TelemetryLeakError,
    TelemetryScrubError,
    TelemetryStore,
    TelemetryStoreError,
    flush_bundle,
    import_openswarm_bundle,
    load_and_verify_bundle,
)
from swarmlab.telemetry.limits import validation_message
from swarmlab.telemetry.r2_publisher import PublishError, R2Publisher, S3Config
from swarmlab.telemetry.schema import RUN_ID_PATTERN
from swarmlab.telemetry.trace_bundle import (
    EmptySelection,
    UnsupportedRename,
    build_trace,
    verify_trace,
)

if TYPE_CHECKING:
    from swarmlab.cluster.ticket_review import FamilyCheckedClient

_TICKET_ROUTER_URL = "http://127.0.0.1:18960/v1"
_EMPTY_SHA256 = sha256_text("")
_GUARD_ENV_DIGEST = sha256_text("swarmlab:cli-step-guard:v1")


class _CliError(ValueError):
    """Domain or input validation error surfaced cleanly to stderr."""


# The CLI layer cannot depend on MCP. Keep local input limits at this boundary.
_MAX_BYTES = 8 << 20
_FLAGS = os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC


def _validate_tree(value: object) -> None:
    remaining = 100_000

    def visit(item: object, depth: int) -> None:
        nonlocal remaining
        remaining -= 1
        if remaining < 0 or depth > 48:
            raise ValueError("JSON complexity limit exceeded")
        if isinstance(item, str):
            item.encode()
        elif isinstance(item, float) and not math.isfinite(item):
            raise ValueError("non-finite number")
        elif isinstance(item, dict):
            for key, child in cast(dict[str, object], item).items():
                visit(key, depth + 1)
                visit(child, depth + 1)
        elif isinstance(item, (list, tuple)):
            for child in cast(list[object], item):
                visit(child, depth + 1)

    visit(value, 0)


@contextmanager
def _parent_fd(path: Path, *, create: bool = False) -> Generator[int]:
    if path.name in ("", ".", "..") or ".." in path.parts or len(path.parts) > 256:
        raise OSError("invalid path")
    root = Path(path.anchor or ".")
    if tempfile.tempdir and path.parent.is_relative_to(Path(os.fsdecode(tempfile.tempdir))):
        root = Path(os.fsdecode(tempfile.tempdir))
    flags = _FLAGS | os.O_DIRECTORY | getattr(os, "O_PATH", os.O_RDONLY)
    fd = os.open(root.resolve(strict=True), flags)
    try:
        for part in path.parent.relative_to(root).parts:
            try:
                child = os.open(part, flags, dir_fd=fd)
            except FileNotFoundError:
                if not create:
                    raise
                with suppress(FileExistsError):
                    os.mkdir(part, dir_fd=fd)
                child = os.open(part, flags, dir_fd=fd)
            old, fd = fd, child
            os.close(old)
        yield fd
    finally:
        os.close(fd)


def _read_file(path: Path, limit: int = _MAX_BYTES) -> bytes:
    if type(limit) is not int or not 0 <= limit <= _MAX_BYTES:
        raise ValueError("invalid read limit")
    with _parent_fd(path) as parent:
        fd = os.open(path.name, _FLAGS | os.O_RDONLY, dir_fd=parent)
        try:
            handle = os.fdopen(fd, "rb")
        except BaseException:
            os.close(fd)
            raise
        with handle as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                raise OSError("regular file required")
            data = stream.read(limit + 1)
            if len(data) > limit:
                raise ValueError("input too large")
            return data


def _read_input(path: Path, limit: int = _MAX_BYTES) -> bytes:
    if type(limit) is not int or not 0 <= limit <= _MAX_BYTES:
        raise ValueError("invalid read limit")
    return _read_operator_file(path, limit)


def _read_operator_file(path: Path, limit: int) -> bytes:
    if type(limit) is not int or not 0 <= limit <= max(_MAX_BYTES, MAX_RESULTS_BYTES):
        raise ValueError("invalid read limit")
    # Operator inputs follow normal filesystem semantics, including /dev/stdin.
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError("input too large")
    return data


def _owned_text(fd: int, mode: str) -> IO[str]:
    try:
        return os.fdopen(fd, mode)
    except BaseException:
        os.close(fd)
        raise


def _write_file(path: Path, text: str) -> None:
    data = text.encode()
    if len(data) > _MAX_BYTES:
        raise ValueError("output too large")
    with _parent_fd(path, create=True) as parent:
        mode = None
        try:
            existing = os.stat(path.name, dir_fd=parent, follow_symlinks=False)
            if not stat.S_ISREG(existing.st_mode):
                raise OSError("regular file required")
            mode = existing.st_mode & 0o777
        except FileNotFoundError:
            pass
        name = ".out-" + secrets.token_hex(16)
        fd = os.open(
            name,
            _FLAGS | os.O_CREAT | os.O_EXCL | os.O_WRONLY,
            0o666 if mode is None else 0o600,
            dir_fd=parent,
        )
        try:
            try:
                handle = os.fdopen(fd, "wb")
            except BaseException:
                os.close(fd)
                raise
            with handle as stream:
                stream.write(data)
                stream.flush()
                if mode is not None:
                    os.fchmod(fd, mode)
            os.replace(name, path.name, src_dir_fd=parent, dst_dir_fd=parent)
        except BaseException:
            with suppress(FileNotFoundError):
                os.unlink(name, dir_fd=parent)
            raise


def _print_json(payload: object) -> None:
    encoded = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False)
    if len(encoded) > _MAX_BYTES:
        raise _CliError("output too large")
    print(encoded)


def _unique_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON key")
    return result


def _load_json_object(path: Path | None, *, allow_stdin: bool = False) -> dict[str, object]:
    try:
        if path is not None:
            raw_text = _read_input(path).decode()
        elif allow_stdin:
            raw_text = sys.stdin.read(_MAX_BYTES + 1)
            if len(raw_text.encode()) > _MAX_BYTES:
                raise _CliError("input too large")
        else:
            raise _CliError("missing JSON input path")
    except OSError as exc:
        raise _CliError(f"cannot read input: {exc}") from exc

    if not raw_text.strip():
        raise _CliError("JSON input is empty")

    try:
        parsed: object = json.loads(raw_text, object_pairs_hook=_unique_fields)
        _validate_tree(parsed)
    except (ValueError, RecursionError) as exc:
        raise _CliError(f"malformed JSON input: {exc}") from exc
    if not isinstance(parsed, dict):
        raise _CliError("JSON input must be an object")
    return cast(dict[str, object], parsed)


def _load_problem(
    *,
    problem_path: Path | None,
    ledger_dir: Path | None,
    problem_id: str | None,
) -> ProblemSpec:
    if problem_path is not None:
        raw = _load_json_object(problem_path)
        try:
            loaded = ProblemSpec.model_validate(raw)
        except ValidationError as exc:
            raise _CliError(f"invalid ProblemSpec JSON: {exc}") from exc
        if problem_id is not None and problem_id.strip() and loaded.problem_id != problem_id:
            raise _CliError(
                f"problem_id mismatch: payload={problem_id!r} != spec={loaded.problem_id!r}"
            )
        return loaded
    if ledger_dir is not None and problem_id:
        store = LedgerStore(ledger_dir, verify_content_ids=True)
        try:
            return store.load_problem(problem_id)
        except (KeyError, FileNotFoundError, LedgerError) as exc:
            raise _CliError(f"problem {problem_id!r} not found in ledger {ledger_dir}") from exc
    raise _CliError("provide --problem <json> or both --ledger <dir> and problem_id")


def _parse_str_tuple(raw: object, field_name: str) -> tuple[str, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, list) or not all(
        isinstance(item, str) for item in cast(list[object], raw)
    ):
        raise _CliError(f"AntiVacuityConfig.{field_name} must be a list of strings")
    return tuple(cast(list[str], raw))


def _parse_cmd_tuples(raw: object) -> tuple[tuple[str, ...], ...]:
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise _CliError("AntiVacuityConfig.hostile_commands must be a list of argv lists")
    if len(cast(list[object], raw)) > 128:
        raise _CliError("too many hostile commands")
    commands: list[tuple[str, ...]] = []
    for item in cast(list[object], raw):
        if not isinstance(item, list) or not all(
            isinstance(tok, str) for tok in cast(list[object], item)
        ):
            raise _CliError("AntiVacuityConfig.hostile_commands entries must be lists of strings")
        if len(cast(list[str], item)) > 256 or any(
            len(token) > 32768 for token in cast(list[str], item)
        ):
            raise _CliError("hostile command too large")
        commands.append(tuple(cast(list[str], item)))
    return tuple(commands)


def _load_anti_vacuity(path: Path | None) -> AntiVacuityConfig | None:
    if path is None:
        return None
    raw = _load_json_object(path)
    allowed_keys = {
        "forbid_dafny_cheats",
        "required_ensures",
        "hostile_commands",
        "expected_targets",
        "max_diagnostic_bytes",
    }
    unknown = set(raw) - allowed_keys
    if unknown:
        raise _CliError(f"unknown AntiVacuityConfig fields: {sorted(unknown)}")
    forbid = raw.get("forbid_dafny_cheats", True)
    if not isinstance(forbid, bool):
        raise _CliError("AntiVacuityConfig.forbid_dafny_cheats must be boolean")
    max_bytes = raw.get("max_diagnostic_bytes", 4096)
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int):
        raise _CliError("AntiVacuityConfig.max_diagnostic_bytes must be int")
    try:
        return AntiVacuityConfig(
            forbid_dafny_cheats=forbid,
            required_ensures=_parse_str_tuple(raw.get("required_ensures"), "required_ensures"),
            hostile_commands=_parse_cmd_tuples(raw.get("hostile_commands")),
            expected_targets=_parse_str_tuple(raw.get("expected_targets"), "expected_targets"),
            max_diagnostic_bytes=max_bytes,
        )
    except ValueError as exc:
        raise _CliError(f"invalid AntiVacuityConfig JSON: {exc}") from exc


def _build_backend(
    backend_name: str,
    *,
    allow_unsandboxed_reason: str | None,
    docker_image: str | None,
) -> ExecutionBackend:
    normalized = backend_name.strip().lower()
    if normalized == "local":
        if allow_unsandboxed_reason is None or not allow_unsandboxed_reason.strip():
            raise _CliError("local backend requires non-empty --allow-unsandboxed-reason")
        return LocalProcessBackend(allow_unsandboxed_reason=allow_unsandboxed_reason.strip())
    if normalized == "docker":
        if docker_image is None or not docker_image.strip():
            raise _CliError("docker backend requires non-empty --docker-image")
        return DockerBackend(image=docker_image.strip())
    if normalized == "openswarm":
        raise _CliError(
            "openswarm backend requires cluster runner configuration (use cluster.coordinator)"
        )
    raise _CliError(f"unsupported backend: {backend_name!r}")


def _parse_steps(raw_steps: object) -> tuple[ToolStep, ...]:
    if raw_steps is None:
        return ()
    if not isinstance(raw_steps, list):
        raise _CliError("steps must be a list of ToolStep objects")
    parsed: list[ToolStep] = []
    for item in cast(list[object], raw_steps):
        try:
            parsed.append(ToolStep.model_validate(item))
        except ValidationError as exc:
            raise _CliError(f"invalid ToolStep: {exc}") from exc
    return tuple(parsed)


def _parse_model_info(raw_model: object, fallback_family: str, fallback_name: str) -> ModelInfo:
    if isinstance(raw_model, dict):
        try:
            return ModelInfo.model_validate(raw_model)
        except ValidationError as exc:
            raise _CliError(f"invalid ModelInfo: {exc}") from exc
    return ModelInfo(family=fallback_family, model_name=fallback_name, inference_mode="unknown")


def _extract_changed_paths(patch_diff: str) -> tuple[str, ...]:
    paths: list[str] = []
    seen: set[str] = set()
    for line in patch_diff.splitlines():
        if not (line.startswith("+++ ") or line.startswith("--- ")):
            continue
        raw = line[4:].split("\t", 1)[0].strip()
        if raw in ("/dev/null", "dev/null"):
            continue
        cleaned = raw.removeprefix("a/").removeprefix("b/")
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            paths.append(cleaned)
    return tuple(paths)


def _build_attempt(
    *,
    problem: ProblemSpec,
    patch_diff: str,
    hypothesis: str,
    contributor_id: str,
    model: ModelInfo,
    parent_attempt_id: str | None = None,
    metadata: dict[str, str] | None = None,
    created_at: datetime | None = None,
) -> Attempt:
    draft = Attempt(
        attempt_id="0" * 64,
        problem_id=problem.problem_id,
        parent_attempt_id=parent_attempt_id,
        base_sha=problem.base_sha,
        contributor_id=contributor_id,
        model=model,
        hypothesis=hypothesis,
        patch_diff=patch_diff,
        changed_paths=_extract_changed_paths(patch_diff),
        created_at=created_at or datetime.now(UTC),
        metadata=metadata or {},
    )
    return draft.model_copy(update={"attempt_id": compute_attempt_id(draft)})


def _build_guard_rejection_receipt(
    problem: ProblemSpec,
    attempt: Attempt,
    reason: str,
) -> VerificationReceipt:
    draft = VerificationReceipt(
        receipt_id="0" * 64,
        attempt_id=attempt.attempt_id,
        problem_id=problem.problem_id,
        verdict=Verdict.REJECTED_HOSTILE,
        metric_value=None,
        metrics={},
        evidence_level=EvidenceLevel.UNTESTED,
        sandbox_kind=SandboxKind.LOCAL_PROCESS,
        security_acceptance=False,
        allow_unsandboxed_reason="patch_guard_rejected_before_execution",
        stdout_sha256=_EMPTY_SHA256,
        stderr_sha256=_EMPTY_SHA256,
        duration_seconds=0.0,
        environment_digest=_GUARD_ENV_DIGEST,
        replayed_from_base_sha=problem.base_sha,
        verified_at=datetime.now(UTC),
        failure_reason=reason,
    )
    return draft.model_copy(update={"receipt_id": compute_receipt_id(draft)})


def _build_error_receipt(
    problem: ProblemSpec,
    attempt: Attempt,
    reason: str,
) -> VerificationReceipt:
    draft = VerificationReceipt(
        receipt_id="0" * 64,
        attempt_id=attempt.attempt_id,
        problem_id=problem.problem_id,
        verdict=Verdict.ERROR,
        metric_value=None,
        metrics={},
        evidence_level=EvidenceLevel.UNTESTED,
        sandbox_kind=SandboxKind.LOCAL_PROCESS,
        security_acceptance=False,
        allow_unsandboxed_reason="witness_infra_failure_before_receipt",
        stdout_sha256=_EMPTY_SHA256,
        stderr_sha256=_EMPTY_SHA256,
        duration_seconds=0.0,
        environment_digest=_GUARD_ENV_DIGEST,
        replayed_from_base_sha=problem.base_sha,
        verified_at=datetime.now(UTC),
        failure_reason=reason,
    )
    return draft.model_copy(update={"receipt_id": compute_receipt_id(draft)})


def _cmd_doctor(_args: argparse.Namespace) -> int:
    print(f"swarmlab {__version__} OK (python {sys.version.split()[0]})")
    return 0


def _cmd_gc(args: argparse.Namespace) -> int:
    if len(args.worker) + len(args.root) + len(args.path) > 128:
        raise _CliError("too many collection targets")
    if args.min_age_s is not None and not (0 <= args.min_age_s <= 1e12):
        raise _CliError("min_age_s must be a finite nonnegative number")
    dry_run = not args.apply
    if args.worker:
        if args.root or args.path or args.thin_pool:
            raise _CliError("--worker cannot be combined with --root, --path or --thin-pool")
        token = os.environ.get(args.worker_token_env, "")
        if len(token) > 16384 or any(len(url) > 8192 for url in args.worker):
            raise _CliError("worker configuration too large")
        if not token:
            raise _CliError(f"{args.worker_token_env} must hold the worker token")
        from swarmlab.cluster.storage_gc import collect_workers

        results, ok = collect_workers(
            args.worker, token=token, dry_run=dry_run, min_age_s=args.min_age_s
        )
        _print_json({"dry_run": dry_run, "workers": results})
        return 0 if ok else 1

    # Validate everything before the first sweep can delete anything.
    marks = Watermarks(args.warning_pct, args.critical_pct)
    roots: list[Path] = [
        path.absolute() for path in args.root or [Path(tempfile.gettempdir()).resolve()]
    ]
    min_age_s = DEFAULT_HOST_MIN_AGE_S if args.min_age_s is None else args.min_age_s
    for root in roots:
        try:
            validate_sweep(root, min_age_s)
        except OSError as exc:
            raise _CliError(f"sweep root must be a readable directory: {root}") from exc
    probed = {str(path): path for path in (Path("/"), *roots, *args.path)}
    thin = probe_lvm_thin_pool(args.thin_pool) if args.thin_pool else None
    reports = {
        str(root): sweep_stale_artifacts(
            root,
            HOST_SCRATCH_RULES,
            min_age_s=min_age_s,
            dry_run=dry_run,
            protected=args.path,
        )
        for root in roots
    }
    _print_json(
        {
            "dry_run": dry_run,
            "storage_health": probe_storage(probed, watermarks=marks, thin_pool=thin).to_dict(),
            "sweeps": {root: report.to_dict() for root, report in reports.items()},
        }
    )
    return int(any(report.errors for report in reports.values()))


def _load_ledger_problem(store: LedgerStore, ledger_path: Path, problem_id: str) -> ProblemSpec:
    try:
        return store.load_problem(problem_id)
    except (KeyError, FileNotFoundError, LedgerError) as exc:
        raise _CliError(f"problem {problem_id!r} not found in ledger {ledger_path}") from exc


def _cmd_frontier(args: argparse.Namespace) -> int:
    ledger_path = Path(args.ledger)
    store = LedgerStore(ledger_path, verify_content_ids=True)
    problem = _load_ledger_problem(store, ledger_path, args.problem_id)
    attempts = store.list_attempts(args.problem_id)
    receipts = store.list_receipts(args.problem_id)
    snapshot = compute_frontier(problem, attempts, receipts)
    _print_json(snapshot.model_dump(mode="json"))
    return 0


def _cmd_resume(args: argparse.Namespace) -> int:
    from swarmlab.cluster.recovery_bundle import recover, verify_local
    from swarmlab.cluster.resume import RoundJournal

    if not re.fullmatch(RUN_ID_PATTERN, args.run_id):
        raise _CliError("invalid run identifier")
    destination = Path(".runs/resume") / args.run_id
    if args.bundle:
        _print_json(
            recover(
                Path(args.bundle),
                run_id=args.run_id,
                destination=None if args.dry_run else destination,
            )
        )
    else:
        journal = RoundJournal(destination)
        try:
            if journal.config.run_id != args.run_id:
                raise _CliError("local journal identity mismatch")
            _print_json(verify_local(journal))
        finally:
            journal.close()
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    if args.bundle or args.replay_oracle:
        from swarmlab.cluster.recovery_bundle import recover

        if not (args.bundle and args.replay_oracle) or any(
            (
                args.attempt,
                args.repo,
                args.ledger,
                args.problem,
                args.problem_id,
                args.anti_vacuity,
                args.require_pass,
                args.backend,
                args.docker_image,
                args.allow_unsandboxed_reason,
            )
        ):
            raise _CliError(
                "bundle verification requires --bundle and --replay-oracle without Witness options"
            )
        _print_json(recover(Path(args.bundle)))
        return 0
    if not args.attempt or not args.repo:
        raise _CliError("Witness verification requires --attempt and --repo")
    problem = _load_problem(
        problem_path=Path(args.problem) if args.problem else None,
        ledger_dir=Path(args.ledger) if args.ledger else None,
        problem_id=args.problem_id,
    )
    raw_attempt = _load_json_object(Path(args.attempt))
    try:
        attempt = Attempt.model_validate(raw_attempt)
    except ValidationError as exc:
        raise _CliError(f"invalid Attempt JSON: {exc}") from exc

    repo_dir = Path(args.repo)
    if not repo_dir.is_dir():
        raise _CliError(f"repository directory not found: {repo_dir}")

    backend = _build_backend(
        args.backend or "local",
        allow_unsandboxed_reason=args.allow_unsandboxed_reason,
        docker_image=args.docker_image,
    )
    anti_vacuity = _load_anti_vacuity(Path(args.anti_vacuity) if args.anti_vacuity else None)
    receipt = verify_attempt(problem, attempt, repo_dir, backend, anti_vacuity=anti_vacuity)

    if args.ledger:
        store = LedgerStore(Path(args.ledger), verify_content_ids=True)
        store.save_problem(problem)
        store.save_attempt(attempt)
        store.save_receipt(receipt)

    _print_json(receipt.model_dump(mode="json"))
    if args.require_pass and receipt.verdict is not Verdict.PASS:
        return 1
    return 0


def _cmd_export_ledger(args: argparse.Namespace) -> int:
    result = export_ledger(
        Path(args.ledger),
        Path(args.out),
        skip_unsafe_niches=args.skip_unsafe_niches,
        drop_stops=args.drop_stops,
    )
    _print_json(
        {
            "ok": True,
            "out": args.out,
            "skipped_niches": result.skipped_niches,
            "dropped_stops": result.dropped_stops,
        }
    )
    return 0


def _cmd_replay(args: argparse.Namespace) -> int:
    ledger_root = Path(args.ledger)
    if not ledger_root.is_dir():
        raise _CliError(f"ledger directory not found: {ledger_root}")
    store = LedgerStore(ledger_root, verify_content_ids=True)
    problem = _load_ledger_problem(store, ledger_root, args.problem_id)
    attempts = store.list_attempts(args.problem_id)
    receipts = store.list_receipts(args.problem_id)
    trajectories = store.list_trajectories(args.problem_id)

    validate_lineage(attempts)
    bad_receipts = [r.receipt_id for r in receipts if not verify_receipt_integrity(r)]
    if bad_receipts:
        raise _CliError(f"receipt integrity failed for: {bad_receipts}")

    report = check_ledger_invariants(store, problem_id=args.problem_id)
    if not report.ok:
        details = [f"{v.code}({v.record_id}): {v.detail}" for v in report.violations]
        raise _CliError("ledger invariants failed: " + "; ".join(details))

    verify_frontier_determinism(problem, attempts, receipts)
    snapshot = compute_frontier(problem, attempts, receipts)
    _print_json(
        {
            "ok": True,
            "problem_id": args.problem_id,
            "attempts": len(attempts),
            "receipts": len(receipts),
            "trajectories": len(trajectories),
            "invariants_ok": report.ok,
            "frontier": snapshot.model_dump(mode="json"),
        }
    )
    return 0


def _cmd_board(args: argparse.Namespace) -> int:
    board = TaskBoard(Path(args.root))
    action = args.board_command
    if action == "list":
        if args.ready:
            tasks = board.ready_tasks(problem_id=args.problem_id)
        else:
            status_filter = TaskStatus(args.status) if args.status else None
            tasks = board.list_tasks(status=status_filter, problem_id=args.problem_id)
        _print_json([task.model_dump(mode="json") for task in tasks])
        return 0
    if action == "claim":
        task = board.claim_task(args.task_id, args.by)
        _print_json(task.model_dump(mode="json"))
        return 0
    if action == "complete":
        task = board.complete_task(args.task_id, args.by)
        _print_json(task.model_dump(mode="json"))
        return 0
    if action == "release":
        task = board.release_task(args.task_id)
        _print_json(task.model_dump(mode="json"))
        return 0
    raise _CliError(f"unknown board subcommand: {action!r}")


def _usd_cents(text: str) -> int:
    """Parse a dollar cap into whole cents, rounding down so the cap is never exceeded."""
    try:
        amount = Decimal(text)
    except InvalidOperation as exc:
        raise argparse.ArgumentTypeError(f"invalid dollar amount: {text!r}") from exc
    if not amount.is_finite() or amount > Decimal(10**12) or amount < Decimal("0.01"):
        raise argparse.ArgumentTypeError("expected at least 0.01 dollars")
    return int(amount * 100)


def _ticket_stop_file(run_dir: Path) -> Path | None:
    """The STOP path this run was bound to, or None for the default one."""
    binding = run_dir / "ticket-owner.json"
    try:
        raw: object = json.loads(_read_file(binding, 65536).decode())
        _validate_tree(raw)
    except FileNotFoundError:
        return None
    except RecursionError as exc:
        raise ValueError("invalid owner binding") from exc
    if (
        not isinstance(raw, list)
        or len(cast(list[object], raw)) != 3
        or not all(isinstance(x, str) for x in cast(list[object], raw))
    ):
        raise ValueError("invalid owner binding")
    return Path(cast(list[str], raw)[2])


def _cmd_ticket_inspect(args: argparse.Namespace) -> int:
    """``report``, ``status`` and ``stop`` need no run lock, so they work during a run."""
    from swarmlab.cluster.ticket_metrics import render_report
    from swarmlab.cluster.ticket_store import TicketStore
    from swarmlab.cluster.ticket_swarm import report_for

    args.run_dir = Path(os.path.realpath(args.run_dir))
    db = args.run_dir / "tickets.sqlite"
    if not db.is_file():
        raise ValueError("missing ticket store")
    store = TicketStore(db, stop_file=_ticket_stop_file(args.run_dir))
    if args.tickets_command == "stop":
        store.stop_file.parent.mkdir(parents=True, exist_ok=True)
        store.stop_file.touch()
        print("STOP set")
        return 0
    if args.tickets_command == "report":
        metrics = report_for(store)
        if args.json:
            _print_json(metrics.to_json())
        else:
            print(render_report(metrics))
        return 0
    rows = [
        {
            "id": e.ticket.id,
            "state": e.state.value,
            "strong": e.strong,
            "failures": e.failures,
            "generation": e.generation,
            "base_sha": e.ticket.base_sha,
            "feedback": scrub_text(e.feedback)[0],
        }
        for e in store.entries()
    ]
    stopped, pending = store.is_stopped(), len(store.pending_remote_sessions())
    if args.json:
        _print_json({"stopped": stopped, "pending_vms": pending, "tickets": rows})
        return 0
    print(f"stopped: {'yes' if stopped else 'no'}, VMs to clean up: {pending}")
    for row in rows:
        feedback = str(row["feedback"]).partition("\n")[0][:200]
        print(f"{row['id']}: {row['state']}" + (f": {feedback}" if feedback else ""))
    return 0


def _ticket_env(*names: str) -> str:
    """First of these ``SWARMLAB_TICKET_`` variables that is set."""
    for name in names:
        if value := os.getenv("SWARMLAB_TICKET_" + name, "").strip():
            if len(value) > 16384:
                raise ValueError("ticket setting too large")
            return value
    raise ValueError("missing " + " or ".join("SWARMLAB_TICKET_" + name for name in names))


def _ticket_client(
    role: str,
    base_url: str | None,
    *shared: str,
    api_key: str | None = None,
    shared_url: str | None = None,
) -> FamilyCheckedClient:
    """Client for one role. ``shared`` names fallback settings, such as ``REVIEWER``."""
    from urllib.parse import urlsplit

    from swarmlab.cluster.ticket_review import Family, FamilyCheckedClient, model_family
    from swarmlab.harness.live_agent import ModelPricing

    names = (role, *shared)
    url = (
        base_url
        or os.getenv(f"SWARMLAB_TICKET_{role}_BASE_URL", "").strip()
        or shared_url
        or _TICKET_ROUTER_URL
    )
    if len(url) > 8192:
        raise ValueError("ticket URL too large")
    model = _ticket_env(role)
    # The pool chat shim can echo a GPT model while actually serving Sonnet.
    path = urlsplit(url.strip()).path.lower().rstrip("/")
    if path.endswith(("/openai", "/openai/v1", "/openai/v1/chat/completions")) and model_family(
        model
    ) not in (Family.OPUS, Family.NEON):
        raise ValueError(f"{role}: unsafe /openai/v1 chat shim; use a verified router")
    try:
        prices = (float(_ticket_env(role + "_INPUT")), float(_ticket_env(role + "_OUTPUT")))
        if not all(0 <= price <= 1e12 for price in prices):
            raise ValueError("invalid ticket pricing")
        pricing = ModelPricing(*prices)
        return FamilyCheckedClient(
            url,
            model,
            pricing=pricing,
            api_key=api_key
            or _ticket_env(
                *(n + suffix for n in names for suffix in ("_API_KEY", "_KEY")), "POOL_KEY"
            ),
        )
    except ValueError as exc:
        raise ValueError(f"{role}: {exc}") from exc


def _ticket_jail_dir() -> Path:
    """A short directory for check VM jails, in memory where the host has a ramdisk."""
    ramdisk = Path("/mnt/ramdisk/tmp")
    return ramdisk if ramdisk.is_dir() else Path("/tmp")


def _cmd_ticket_pipeline(args: argparse.Namespace) -> int:
    import socket
    from dataclasses import replace

    from swarmlab.cluster.ticket_git import fetch_main_head, run_git
    from swarmlab.cluster.ticket_metrics import render_report
    from swarmlab.cluster.ticket_publisher import GhPullRequests
    from swarmlab.cluster.ticket_review import Family, Reviewer, is_strong, model_family
    from swarmlab.cluster.ticket_session import (
        CheckedBackend,
        FirecrackerTicketSessionFactory,
        make_ticket_check_runner,
        validate_worker,
    )
    from swarmlab.cluster.ticket_store import State, TicketStore
    from swarmlab.cluster.ticket_swarm import (
        MAX_AGENTS,
        MAX_GATE_CPUS,
        MAX_GATE_TIMEOUT_SECONDS,
        TicketSwarmCoordinator,
        admit_tickets,
        lint_new_tickets,
        requeue_ticket,
    )
    from swarmlab.harness.live_agent import RepoSource
    from swarmlab.sandbox.openswarm import (
        OpenSwarmBackend,
        OpenSwarmJailedRunner,
        OpenSwarmRunnerConfig,
    )
    from swarmlab.sandbox.ticket_checker import GUEST_PATH

    action = args.tickets_command
    # Validate everything first: ticket-owner.json binds the run directory for good.
    validate_worker(args.worker_host, args.worker_tag)
    if socket.gethostname().lower().split(".")[0] == "robot-swarm-6":
        raise ValueError("Witness coordinator refused")
    if args.run_usd > 4000 or args.ticket_usd > 400:
        raise ValueError("invalid spend cap: at most 40 dollars per run and 4 per ticket")
    if not 1 <= args.max_checks <= 5:
        raise ValueError("--max-checks must be 1..5")
    if not args.repo.is_dir():
        raise ValueError("--repo is not a directory")
    run_git(args.repo, "rev-parse", "--git-dir")
    config = OpenSwarmRunnerConfig(
        kernel_path=Path(_ticket_env("KERNEL")),
        rootfs_path=Path(_ticket_env("ROOTFS")),
        verifier_command=tuple(shlex.split(args.verifier_cmd or _ticket_env("VERIFIER"))),
        slot_id="ticket",
        memory_mib=4096,
        chroot_base_dir=args.jail_dir or _ticket_jail_dir(),
        guest_path=GUEST_PATH,
        host_overhead_seconds=180,
        max_output_bytes=8 << 20,
    )
    new: tuple[WorkTicket, ...] = ()
    open_pr_files: tuple[str, ...] = ()
    clients: dict[str, FamilyCheckedClient] = {}
    if action == "admit":
        payloads = load_ticket_payloads(args.path)
        open_pr_files = parse_open_pr_files(args.open_pr_files)
        try:
            new = tuple(decode_ticket(payload) for _, payload in payloads)
        except ValueError as exc:
            errors = lint_payloads(payloads).errors
            raise ValueError(
                "\n".join(f"{e.ticket}: {e.code}: {e.field}: {e.message}" for e in errors)
            ) from exc
    elif action == "run":
        if not 1 <= args.max_agents <= MAX_AGENTS:
            raise ValueError(f"--max-agents must be 1..{MAX_AGENTS}")
        if not 1 <= args.gate_timeout_seconds <= MAX_GATE_TIMEOUT_SECONDS:
            raise ValueError(f"--gate-timeout-seconds must be 1..{MAX_GATE_TIMEOUT_SECONDS}")
        if not 1 <= args.gate_cpus <= MAX_GATE_CPUS:
            raise ValueError(f"--gate-cpus must be 1..{MAX_GATE_CPUS}")
        _ticket_env("TOKEN")
        clients["WRITER"] = _ticket_client("WRITER", args.writer_base_url)
        clients["STRONG_WRITER"] = _ticket_client("STRONG_WRITER", args.strong_writer_base_url)
        shared_url = (
            args.reviewer_base_url or os.getenv("SWARMLAB_TICKET_REVIEWER_BASE_URL", "").strip()
        )
        for role in ("OPUS", "NEON", "ASTRA"):
            clients[role] = _ticket_client(
                role,
                getattr(args, role.lower() + "_base_url"),
                "REVIEWER",
                shared_url=shared_url,
                api_key=getattr(args, role.lower() + "_api_key"),
            )
            if model_family(clients[role].model_info.model_name) is not Family[role]:
                raise ValueError(f"SWARMLAB_TICKET_{role} names a model of another family")
        model_family(clients["WRITER"].model_info.model_name)
        if not is_strong(clients["STRONG_WRITER"].model_info.model_name):
            raise ValueError("SWARMLAB_TICKET_STRONG_WRITER must name a strong model")
    prs = GhPullRequests(args.repository) if action == "run" else None
    reviewers = [Reviewer(clients[r]) for r in ("OPUS", "NEON", "ASTRA") if r in clients]

    args.run_dir = Path(os.path.realpath(args.run_dir))
    with (
        _parent_fd(args.run_dir / "owner.lock", create=True) as parent,
        _owned_text(
            os.open(
                "owner.lock", _FLAGS | os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600, dir_fd=parent
            ),
            "a",
        ) as lock,
    ):
        if not stat.S_ISREG(os.fstat(lock.fileno()).st_mode):
            raise ValueError("regular lock required")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("run already owned") from exc
        store = TicketStore(
            args.run_dir / "tickets.sqlite", stop_file=args.stop_file, run_cents=args.run_usd
        )
        entries = {e.ticket.id: e for e in store.entries()}
        tickets = new if action == "admit" else tuple(e.ticket for e in entries.values())
        if not tickets or any(Decimal(str(t.budget.usd)) * 100 > args.ticket_usd for t in tickets):
            raise ValueError("missing tickets or ticket exceeds cap")
        if action == "admit":
            lint_new_tickets(store, new, open_pr_files, args.frozen_path)
        if action == "requeue" and (unknown := sorted(set(args.ticket_id) - set(entries))):
            raise ValueError(f"unknown tickets: {', '.join(unknown)}")
        # VM IDs and STOP belong to this exact run, even after a crash.
        binding = args.run_dir / "ticket-owner.json"
        identity = json.dumps(
            [args.worker_host, str(args.repo.resolve()), str(store.stop_file.absolute())]
        )
        if binding.exists():
            if _read_file(binding, 65536).decode() != identity:
                raise ValueError("worker, repo or STOP path changed")
        else:
            with (
                _parent_fd(binding) as parent,
                _owned_text(
                    os.open(
                        binding.name,
                        _FLAGS | os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                        0o600,
                        dir_fd=parent,
                    ),
                    "w",
                ) as owner,
            ):
                owner.write(identity)
                owner.flush()
                os.fsync(owner.fileno())
        store.limit_run(args.run_usd)

        backend = OpenSwarmBackend(OpenSwarmJailedRunner(config, cancel=store.is_stopped))
        if prs is None:
            check = make_ticket_check_runner(
                args.repo, CheckedBackend(backend, store, args.max_checks), store
            )
            if action == "requeue":
                main_sha = fetch_main_head(args.repo)
                for ticket_id in dict.fromkeys(args.ticket_id):
                    requeue_ticket(store, entries[ticket_id], main_sha, lambda t: check(t, None))
                    print(f"{ticket_id}: ready")
                return 0
            admit_tickets(
                store,
                new,
                lambda t: check(t, None),
                open_pr_files=open_pr_files,
                frozen=args.frozen_path,
            )
            admitted = {t.id for t in new}
            held = [e for e in store.entries() if e.ticket.id in admitted and e.state == State.HELD]
            for e in held:
                print(f"{e.ticket.id}: held: {scrub_text(e.feedback)[0]}", file=sys.stderr)
            if store.is_stopped():
                print("run stopped", file=sys.stderr)
            return int(store.is_stopped() or bool(held))
        sessions = FirecrackerTicketSessionFactory(
            args.worker_host,
            RepoSource(repo_path=str(args.repo.resolve())),
            store,
            token=_ticket_env("TOKEN"),
            tags=args.worker_tag,
        )
        # Parallel gates need memory for one pytest process per vCPU, plus pyright.
        gate_config = replace(
            config,
            cpus=args.gate_cpus,
            memory_mib=max(config.memory_mib, 2048 * args.gate_cpus),
        )
        coordinator = TicketSwarmCoordinator(
            store,
            args.repo,
            sessions,
            backend,
            clients["WRITER"],
            reviewers,
            prs,
            strong_writer=clients["STRONG_WRITER"],
            max_agents=args.max_agents,
            max_checks=args.max_checks,
            gate_timeout_seconds=args.gate_timeout_seconds,
            gate_backend=OpenSwarmBackend(
                OpenSwarmJailedRunner(gate_config, cancel=store.is_stopped)
            ),
            gate_cpus=args.gate_cpus,
        )
        print(render_report(coordinator.run()))
        if coordinator.uncleaned:
            print(
                f"{len(coordinator.uncleaned)} VMs not confirmed deleted; "
                "the next run on this directory cleans them up",
                file=sys.stderr,
            )
        if store.is_stopped():
            print("run stopped", file=sys.stderr)
            return 1
        if unfinished := coordinator.unfinished():
            print(f"unfinished, run again: {', '.join(unfinished)}", file=sys.stderr)
        return int(bool(unfinished))


def _cmd_tickets_lint(args: argparse.Namespace) -> int:
    report = lint_payloads(
        load_ticket_payloads(args.path),
        open_pr_files=parse_open_pr_files(args.open_pr_files) if args.open_pr_files else (),
        extra_frozen_paths=args.frozen_path,
    )
    if args.format == "json":
        _print_json(report.to_json())
    else:
        for error in report.errors:
            print(f"{error.ticket}: {error.code}: {error.field}: {error.message}")
        print(f"{len(report.tickets)} tickets, {len(report.errors)} errors")
    return 0 if report.ok else 1


def _cmd_export_trajectories(args: argparse.Namespace) -> int:
    ledger_root = Path(args.ledger)
    if not ledger_root.is_dir():
        raise _CliError(f"ledger directory not found: {ledger_root}")
    store = LedgerStore(ledger_root, verify_content_ids=True)
    records = store.list_trajectories(args.problem_id)
    out_path = Path(args.out)
    fmt = args.format

    if fmt in ("rlvr", "grpo"):
        count = TrajectoryExporter.export_rlvr_jsonl(records, out_path)
    elif fmt == "sft":
        sft_records: list[TrajectoryRecord] = [
            rec for rec in records if rec.verdict is Verdict.PASS and rec.reward_scalar > 1.0
        ]
        count = TrajectoryExporter.export_rlvr_jsonl(sft_records, out_path)
    elif fmt == "dpo":
        direction: MetricDirection | dict[str, MetricDirection]
        if args.direction:
            direction = MetricDirection(args.direction)
        else:
            directions: dict[str, MetricDirection] = {}
            for pid in sorted({rec.problem_id for rec in records}):
                directions[pid] = store.load_problem(pid).verifier.direction
            direction = directions
        count = TrajectoryExporter.export_preference_pairs_jsonl(
            records,
            out_path,
            direction=direction,
        )
    else:
        raise _CliError(f"unsupported export format: {fmt!r}")

    _print_json({"ok": True, "format": fmt, "count": count, "out": str(out_path)})
    return 0


def _cmd_import_flashprove(args: argparse.Namespace) -> int:
    results_path = Path(args.results_yaml)
    parsed = parse_flashprove_results_yaml(
        _read_operator_file(results_path, MAX_RESULTS_BYTES).decode()
    )
    baseline = extract_cpu_verifier_baseline(
        parsed,
        result_id=args.result_id,
        metric_name=args.metric_name,
    )
    problem = build_flashprove_cpu_verifier_problem(
        base_sha=args.base_sha,
        baseline_metric=baseline.value,
        repo_url=args.repo_url,
    )

    lock_verified = False
    if args.lock:
        lock_path = Path(args.lock)
        try:
            # The adapter reads at most MAX_LOCK_BYTES + 1, including streams.
            verify_problem_lock(problem, lock_path)
        except RecursionError as exc:
            raise _CliError("problem lock too deep") from exc
        lock_verified = True

    out_path = Path(os.path.realpath(args.out)) if args.out else None

    if args.ledger:
        store = LedgerStore(Path(args.ledger), verify_content_ids=True)
        store.save_problem(problem)

    if out_path is not None:
        _write_file(
            out_path,
            json.dumps(problem.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
        )

    _print_json(
        {
            "ok": True,
            "lock_verified": lock_verified,
            "baseline": baseline.model_dump(mode="json"),
            "problem": problem.model_dump(mode="json"),
        }
    )
    return 0


def _cmd_step_propose(args: argparse.Namespace) -> int:
    payload = _load_json_object(Path(args.input) if args.input else None, allow_stdin=True)
    problem_id = payload.get("problem_id")
    base_sha = payload.get("base_sha")
    if not isinstance(problem_id, str) or not problem_id.strip():
        raise _CliError("step propose requires string 'problem_id'")
    if not isinstance(base_sha, str) or not base_sha.strip():
        raise _CliError("step propose requires string 'base_sha'")

    problem: ProblemSpec | None = None
    if args.problem or args.ledger:
        problem = _load_problem(
            problem_path=Path(args.problem) if args.problem else None,
            ledger_dir=Path(args.ledger) if args.ledger else None,
            problem_id=problem_id,
        )

    prompt_text: str
    if problem is not None:
        prior = payload.get("prior_feedback")
        frontier_ctx = (
            f"iteration={payload.get('iteration_index', 0)} "
            f"repair_turn={payload.get('repair_turn', 0)} "
            f"prior_feedback={json.dumps(prior, sort_keys=True)}"
        )
        prompt_text = build_research_prompt(problem, frontier_ctx)
    else:
        prompt_text = json.dumps(payload, sort_keys=True)

    if args.adapter_cmd:
        if problem is None:
            raise _CliError("step propose --adapter-cmd requires --problem or --ledger")
        model_info = ModelInfo(
            family=args.model_family,
            model_name=args.model_name,
            inference_mode="external_cli",
        )
        adapter = ExternalCommandAdapter(
            command=tuple(args.adapter_cmd),
            model_info=model_info,
        )
        proposal = adapter.propose(problem, prompt_text)
        patch_diff = proposal.patch_diff
        hypothesis = proposal.hypothesis
        model_payload = proposal.model.model_dump(mode="json")
        steps_payload = [step.model_dump(mode="json") for step in proposal.steps]
        prompt_text = proposal.prompt_text
    else:
        if args.patch_file:
            try:
                patch_diff = _read_input(Path(args.patch_file), _MAX_BYTES).decode("utf-8")
                patch_diff = patch_diff.replace("\r\n", "\n").replace("\r", "\n")
            except OSError as exc:
                raise _CliError(f"cannot read --patch-file: {exc}") from exc
        elif args.patch is not None:
            patch_diff = args.patch
        elif isinstance(payload.get("patch_diff"), str):
            patch_diff = cast(str, payload["patch_diff"])
        else:
            raise _CliError(
                "step propose requires --patch-file, --patch, --adapter-cmd, or payload patch_diff"
            )
        hypothesis = args.hypothesis or "cli step proposal"
        model_info = ModelInfo(
            family=args.model_family,
            model_name=args.model_name,
            inference_mode="unknown",
        )
        model_payload = model_info.model_dump(mode="json")
        steps_payload = [
            ToolStep(
                step_index=0,
                tool_name="cli_propose",
                input_summary=f"problem={problem_id}",
                output_summary=f"patch_bytes={len(patch_diff.encode('utf-8'))}",
                exit_code=0,
            ).model_dump(mode="json")
        ]

    _print_json(
        {
            "ok": True,
            "problem_id": problem_id,
            "base_sha": base_sha,
            "hypothesis": hypothesis,
            "patch_diff": patch_diff,
            "patch_diff_sha256": sha256_text(patch_diff),
            "model": model_payload,
            "steps": steps_payload,
            "prompt_text": prompt_text,
        }
    )
    return 0


def _cmd_step_guard(args: argparse.Namespace) -> int:
    payload = _load_json_object(Path(args.input) if args.input else None, allow_stdin=True)
    problem_id = payload.get("problem_id")
    patch_diff = payload.get("patch_diff")
    if not isinstance(patch_diff, str):
        raise _CliError("step guard requires string 'patch_diff'")
    problem = _load_problem(
        problem_path=Path(args.problem) if args.problem else None,
        ledger_dir=Path(args.ledger) if args.ledger else None,
        problem_id=problem_id if isinstance(problem_id, str) else None,
    )

    try:
        guard = bounded(
            inspect_unified_diff,
            patch_diff,
            allowed_paths=problem.allowed_paths,
            frozen_paths=problem.frozen_paths,
        )
    except ScanError as exc:
        raise _CliError(str(exc)) from exc
    violations: list[str] = []
    if not guard.ok and guard.reason:
        violations.append(guard.reason)

    anti_vacuity = _load_anti_vacuity(Path(args.anti_vacuity) if args.anti_vacuity else None)
    allowed = guard.ok
    if allowed and anti_vacuity is not None:
        try:
            report = bounded(check_static_anti_vacuity, patch_diff, anti_vacuity)
        except ScanError as exc:
            raise _CliError(str(exc)) from exc
        if not report.ok:
            allowed = False
            violations.extend(report.violations)

    _print_json(
        {
            "ok": True,
            "allowed": allowed,
            "changed_paths": list(guard.touched_paths),
            "violations": violations,
        }
    )
    return 0


def _cmd_step_witness(args: argparse.Namespace) -> int:
    payload = _load_json_object(Path(args.input) if args.input else None, allow_stdin=True)
    problem_id = payload.get("problem_id")
    patch_diff = payload.get("patch_diff")
    if not isinstance(patch_diff, str):
        raise _CliError("step witness requires string 'patch_diff'")

    problem = _load_problem(
        problem_path=Path(args.problem) if args.problem else None,
        ledger_dir=Path(args.ledger) if args.ledger else None,
        problem_id=problem_id if isinstance(problem_id, str) else None,
    )
    repo_dir = Path(args.repo)
    if not repo_dir.is_dir():
        raise _CliError(f"repository directory not found: {repo_dir}")

    raw_kind = payload.get("sandbox_kind")
    payload_kind = (
        raw_kind.strip().lower() if isinstance(raw_kind, str) and raw_kind.strip() else None
    )
    if (
        args.backend is not None
        and payload_kind is not None
        and args.backend.strip().lower() != payload_kind
    ):
        raise _CliError(
            f"step witness --backend {args.backend!r} disagrees with payload sandbox_kind {payload_kind!r}"
        )
    backend_name = args.backend if args.backend is not None else (payload_kind or "local")

    backend = _build_backend(
        backend_name,
        allow_unsandboxed_reason=args.allow_unsandboxed_reason,
        docker_image=args.docker_image,
    )

    propose_out = payload.get("propose_output")
    propose_dict = (
        cast(dict[str, object], propose_out) if isinstance(propose_out, dict) else payload
    )
    raw_hyp = propose_dict.get("hypothesis")
    hypothesis = raw_hyp if isinstance(raw_hyp, str) and raw_hyp.strip() else "cli witness attempt"
    raw_parent = propose_dict.get("parent_attempt_id")
    parent_attempt_id = raw_parent if isinstance(raw_parent, str) and raw_parent.strip() else None
    model = _parse_model_info(propose_dict.get("model"), "cli", "step-witness")

    attempt = _build_attempt(
        problem=problem,
        patch_diff=patch_diff,
        hypothesis=hypothesis,
        contributor_id=args.contributor_id,
        model=model,
        parent_attempt_id=parent_attempt_id,
    )
    anti_vacuity = _load_anti_vacuity(Path(args.anti_vacuity) if args.anti_vacuity else None)
    receipt = verify_attempt(problem, attempt, repo_dir, backend, anti_vacuity=anti_vacuity)

    _print_json(
        {
            "ok": True,
            "passed": receipt.verdict is Verdict.PASS,
            "verdict": receipt.verdict.value,
            "attempt": attempt.model_dump(mode="json"),
            "receipt": receipt.model_dump(mode="json"),
        }
    )
    return 0


def _cmd_step_record(args: argparse.Namespace) -> int:
    payload = _load_json_object(Path(args.input) if args.input else None, allow_stdin=True)
    store = LedgerStore(Path(args.ledger), verify_content_ids=True)

    problem_id = payload.get("problem_id")
    problem = _load_problem(
        problem_path=Path(args.problem) if args.problem else None,
        ledger_dir=Path(args.ledger),
        problem_id=problem_id if isinstance(problem_id, str) else None,
    )
    store.save_problem(problem)
    # Serialize the read/append decision for this ledger, including retries
    # after a writer stopped between attempt, receipt, and trajectory writes.
    # The directory is locked because an imported ledger has no per-problem file.
    lock = os.open(store.root, os.O_RDONLY)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _record_step(args, store, problem, payload)
    finally:
        os.close(lock)


def _record_step(
    args: argparse.Namespace, store: LedgerStore, problem: ProblemSpec, payload: dict[str, object]
) -> int:
    propose_out = payload.get("propose_output")
    if not isinstance(propose_out, dict):
        raise _CliError("step record requires object 'propose_output'")
    propose_dict = cast(dict[str, object], propose_out)

    propose_patch = propose_dict.get("patch_diff")
    if not isinstance(propose_patch, str):
        raise _CliError("step record requires string 'propose_output.patch_diff'")
    expected_patch_sha = sha256_text(propose_patch)

    raw_propose_sha = propose_dict.get("patch_diff_sha256")
    if raw_propose_sha is not None and (
        not isinstance(raw_propose_sha, str) or raw_propose_sha != expected_patch_sha
    ):
        raise _CliError("propose_output.patch_diff_sha256 does not match propose_output.patch_diff")
    raw_top_patch = payload.get("patch_diff")
    if raw_top_patch is not None and (
        not isinstance(raw_top_patch, str) or raw_top_patch != propose_patch
    ):
        raise _CliError("payload.patch_diff does not match propose_output.patch_diff")
    raw_top_sha = payload.get("patch_diff_sha256")
    if raw_top_sha is not None and (
        not isinstance(raw_top_sha, str) or raw_top_sha != expected_patch_sha
    ):
        raise _CliError("payload.patch_diff_sha256 does not match propose_output.patch_diff")

    guard_out = payload.get("guard_output")
    if not isinstance(guard_out, dict):
        raise _CliError("step record requires object 'guard_output'")
    guard_dict = cast(dict[str, object], guard_out)
    guard_allowed = guard_dict.get("allowed")
    if not isinstance(guard_allowed, bool):
        raise _CliError("step record requires boolean 'guard_output.allowed'")

    witness_out = payload.get("witness_output")
    if witness_out is not None and not isinstance(witness_out, dict):
        raise _CliError("step record 'witness_output' must be an object or null")
    witness_dict = cast(dict[str, object], witness_out) if isinstance(witness_out, dict) else None

    existing_attempts = store.list_attempts(problem.problem_id)
    existing_receipts = store.list_receipts(problem.problem_id)
    existing_trajectories = store.list_trajectories(problem.problem_id)
    prior_frontier = compute_frontier(problem, existing_attempts, existing_receipts)
    reference_best = (
        prior_frontier.best_metric
        if prior_frontier.best_metric is not None
        else problem.baseline_metric
    )

    attempt: Attempt
    receipt: VerificationReceipt
    if witness_dict is not None and "attempt" in witness_dict and "receipt" in witness_dict:
        if guard_allowed is not True or guard_dict.get("ok") is not True:
            raise _CliError(
                "step record refused witness receipt because guard_output did not allow the patch"
            )
        try:
            attempt = Attempt.model_validate(witness_dict["attempt"])
            receipt = VerificationReceipt.model_validate(witness_dict["receipt"])
        except ValidationError as exc:
            raise _CliError(f"invalid witness attempt/receipt in record payload: {exc}") from exc
        if attempt.patch_diff != propose_patch:
            raise _CliError("witness attempt.patch_diff does not match propose_output.patch_diff")
        if attempt.problem_id != problem.problem_id or receipt.problem_id != problem.problem_id:
            raise _CliError("witness attempt/receipt problem_id does not match ProblemSpec")
        if (
            attempt.base_sha != problem.base_sha
            or receipt.replayed_from_base_sha != problem.base_sha
        ):
            raise _CliError("witness attempt/receipt base_sha does not match ProblemSpec")
        if receipt.attempt_id != attempt.attempt_id:
            raise _CliError("witness receipt.attempt_id does not match attempt.attempt_id")
        if compute_attempt_id(attempt) != attempt.attempt_id:
            raise _CliError("witness attempt.attempt_id failed content-ID verification")
        if not verify_receipt_integrity(receipt):
            raise _CliError("witness receipt failed integrity verification")
    else:
        fallback = "witness-error proposal" if guard_allowed else "guard-rejected proposal"
        raw_hyp = propose_dict.get("hypothesis")
        hypothesis = raw_hyp if isinstance(raw_hyp, str) and raw_hyp.strip() else fallback
        raw_parent = propose_dict.get("parent_attempt_id")
        parent = raw_parent if isinstance(raw_parent, str) and raw_parent.strip() else None
        replay_key = canonical_sha256(
            [problem.base_sha, args.contributor_id, propose_dict, guard_dict, witness_dict]
        )
        previous = next(
            (a for a in existing_attempts if a.metadata.get("cli_failure_key") == replay_key), None
        )
        attempt = _build_attempt(
            problem=problem,
            patch_diff=propose_patch,
            hypothesis=hypothesis,
            contributor_id=args.contributor_id,
            model=_parse_model_info(propose_dict.get("model"), "cli", "step-record"),
            parent_attempt_id=parent,
            metadata={"cli_failure_key": replay_key},
            created_at=previous.created_at if previous else None,
        )
        if guard_allowed:
            raw_err = witness_dict.get("error") if witness_dict is not None else None
            reason = (
                raw_err.strip()
                if isinstance(raw_err, str) and raw_err.strip()
                else "witness execution failed or produced no receipt after guard allow"
            )
            receipt = _build_error_receipt(problem, attempt, reason)
        else:
            violations = guard_dict.get("violations")
            reason = (
                ", ".join(str(v) for v in cast(list[object], violations))
                if isinstance(violations, list) and violations
                else "patch rejected by guard"
            )
            receipt = _build_guard_rejection_receipt(problem, attempt, reason)
        # The receipt ID excludes observational timestamps, but save_receipt
        # compares every byte. Preserve the first observation on partial replays.
        receipt = next(
            (r for r in existing_receipts if r.receipt_id == receipt.receipt_id), receipt
        )

    if attempt.parent_attempt_id is not None:
        validate_lineage([*existing_attempts, attempt])

    promoted = False
    marginal_delta = 0.0
    if (
        receipt.verdict is Verdict.PASS
        and receipt.metric_value is not None
        and math.isfinite(receipt.metric_value)
    ):
        if reference_best is None:
            promoted = True
        else:
            marginal_delta = compute_marginal_delta(
                problem.verifier.direction,
                reference_best,
                receipt.metric_value,
            )
            promoted = marginal_delta > 0.0

    existing_traj = next(
        (
            rec
            for rec in existing_trajectories
            if rec.receipt_id == receipt.receipt_id and rec.attempt_id == attempt.attempt_id
        ),
        None,
    )
    if existing_traj is not None:
        store.save_attempt(attempt)
        store.save_receipt(receipt)
        _print_json(
            {
                "ok": True,
                "idempotent_replay": True,
                "attempt_id": attempt.attempt_id,
                "receipt_id": receipt.receipt_id,
                "trajectory_id": existing_traj.trajectory_id,
                "verdict": receipt.verdict.value,
                "promoted": existing_traj.marginal_delta > 0.0
                or (receipt.verdict is Verdict.PASS and existing_traj.reward_scalar >= 1.0),
                "marginal_delta": existing_traj.marginal_delta,
                "reward_scalar": existing_traj.reward_scalar,
            }
        )
        return 0

    steps = _parse_steps(propose_dict.get("steps"))
    raw_prompt = propose_dict.get("prompt_text")
    prompt_text = raw_prompt if isinstance(raw_prompt, str) else json.dumps(propose_dict)
    seen_digests = {sha256_text(existing.patch_diff) for existing in existing_attempts}
    is_duplicate = not attempt.patch_diff.strip() or sha256_text(attempt.patch_diff) in seen_digests

    trajectory = build_trajectory(
        attempt=attempt,
        receipt=receipt,
        steps=steps,
        prompt_text=prompt_text,
        marginal_delta=marginal_delta,
        reference_best=reference_best,
        promoted=promoted,
        is_duplicate=is_duplicate,
    )

    store.save_attempt(attempt)
    store.save_receipt(receipt)
    store.save_trajectory(trajectory)

    _print_json(
        {
            "ok": True,
            "idempotent_replay": False,
            "attempt_id": attempt.attempt_id,
            "receipt_id": receipt.receipt_id,
            "trajectory_id": trajectory.trajectory_id,
            "verdict": receipt.verdict.value,
            "promoted": promoted,
            "marginal_delta": marginal_delta,
            "reward_scalar": trajectory.reward_scalar,
        }
    )
    return 0


def _datasets(store: LedgerStore, rows: list[TrajectoryRecord], dest: Path) -> dict[str, int]:
    directions = {p: store.load_problem(p).verifier.direction for p in {r.problem_id for r in rows}}
    improving = [r for r in rows if r.verdict is Verdict.PASS and r.reward_scalar > 1]
    return {
        "rlvr": TrajectoryExporter.export_rlvr_jsonl(rows, dest / "rlvr.jsonl", scrub_on_fly=True),
        "sft": TrajectoryExporter.export_rlvr_jsonl(
            improving, dest / "sft.jsonl", scrub_on_fly=True
        ),
        "dpo": TrajectoryExporter.export_preference_pairs_jsonl(
            rows, dest / "dpo.jsonl", direction=directions, scrub_on_fly=True
        ),
    }


def _release(args: argparse.Namespace) -> int:
    # Do not surface validation input, credential values or transport exceptions.
    category = "config"
    try:
        secrets = tuple(os.environ[name] for name in args.extra_secret_env)
        if any(not secret for secret in secrets):
            raise ValueError("empty secret")
        if args.action == "bundle":
            if not args.problem_id and not args.all_problems:
                raise _CliError("config: supply --problem-id or --all-problems")
            if args.detail_level == "summary_only" and args.dvr_detail_level == "full":
                raise _CliError("config: summary releases cannot include full DVR")
            category = "integrity"
            m = build_trace(
                args.ledger,
                args.out,
                args.run_id,
                DetailLevel(args.detail_level),
                args.telemetry_db,
                args.problem_id,
                secrets,
                scrub_text,
                _datasets,
                all_problems=args.all_problems,
                allow_empty=args.allow_empty,
                dvr_level=DetailLevel(args.dvr_detail_level) if args.dvr_detail_level else None,
            )
        elif args.action == "verify":
            category = "integrity"
            m, _ = verify_trace(args.bundle, scrub_text, secrets, allow_empty=args.allow_empty)
        else:
            config = S3Config(
                endpoint=args.endpoint,
                bucket=args.bucket,
                prefix=args.prefix,
                region=args.region,
                access_key_id="dryrun" if args.dry_run else os.environ["SWARMLAB_R2_ACCESS_KEY_ID"],
                secret_access_key="dryrun"
                if args.dry_run
                else os.environ["SWARMLAB_R2_SECRET_ACCESS_KEY"],
            )
            publisher = R2Publisher(config)
            category = "integrity"
            if args.command == "telemetry":
                result = publisher.publish_bundle(args.bundle, args.run_id, dry_run=args.dry_run)
            else:
                result = publisher.publish_trace(
                    args.bundle,
                    scrub_text,
                    dry_run=args.dry_run,
                    secrets=secrets,
                    allow_empty=args.allow_empty,
                )
            _print_json(
                {
                    "dry_run": args.dry_run,
                    "run_id": result.run_id,
                    "keys": result.uploaded_keys,
                    "manifest_sha256": result.manifest_sha256,
                    "index_bytes_sha256": result.index_bytes_sha256,
                    "bucket": args.bucket,
                }
            )
            return 0
        _print_json(m.model_dump(mode="json", exclude={"files"}))
        return 0
    except _CliError:
        raise
    except UnsupportedRename as exc:
        raise _CliError(f"config: {exc}") from None
    except EmptySelection:
        raise _CliError("config: empty ledger selection; use --allow-empty to permit") from None
    except TelemetryScrubError:
        category = "scrub"
    except PublishError:
        category = "transport"
    except Exception:
        pass
    raise _CliError(f"release failed: {category}") from None


def _cmd_telemetry_flush(args: argparse.Namespace) -> int:
    db = Path(args.db)
    if not db.is_file():
        raise _CliError("telemetry database not found")
    with TelemetryStore(db) as store:
        runtime, note = store.provenance(args.run_id)
        manifest = flush_bundle(
            store.iter_events(args.run_id),
            Path(args.out),
            args.run_id,
            detail_level=DetailLevel(args.detail_level),
            max_events_per_chunk=args.chunk_size,
            source_runtime=runtime,
            openswarm_attestation_note=note,
        )
    _print_json(
        {
            "run_id": manifest.run_id,
            "event_count": manifest.event_count,
            "chunks": len(manifest.chunks),
            "keyframes": len(manifest.keyframes),
            "detail_level": manifest.detail_level.value,
            "manifest_sha256": manifest.manifest_sha256,
        }
    )
    return 0


def _cmd_telemetry_verify(args: argparse.Namespace) -> int:
    verified = load_and_verify_bundle(Path(args.bundle), args.run_id)
    _print_json(
        {
            "ok": True,
            "run_id": verified.manifest.run_id,
            "event_count": len(verified.events),
            "keyframes": len(verified.keyframes),
            "source_runtime": verified.manifest.source_runtime.value,
            "manifest_sha256": verified.manifest.manifest_sha256,
        }
    )
    return 0


def _cmd_telemetry_import_openswarm(args: argparse.Namespace) -> int:
    manifest, report = import_openswarm_bundle(
        Path(args.export_dir),
        args.run_id,
        Path(args.out),
        detail_level=DetailLevel(args.detail_level),
    )
    _print_json(
        {**report.to_json(), "run_id": manifest.run_id, "manifest_sha256": manifest.manifest_sha256}
    )
    return 0


def _nonnegative(text: str | bool) -> float:
    value = float(text)
    if type(text) is bool or not 0 <= value <= 1e12:
        raise argparse.ArgumentTypeError("expected a finite nonnegative number")
    return value


def _positive(text: str | bool) -> int:
    value = int(text)
    if type(text) is bool or not 1 <= value <= 1_000_000:
        raise argparse.ArgumentTypeError("expected a positive bounded integer")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="swarmlab",
        description="Deterministic autonomous research swarm harness.",
    )
    parser.add_argument("--version", action="version", version=f"swarmlab {__version__}")
    sub = parser.add_subparsers(dest="command")

    # doctor
    p_doctor = sub.add_parser("doctor", help="Verify local environment and gate readiness.")
    p_doctor.set_defaults(handler=_cmd_doctor)

    # gc
    p_gc = sub.add_parser("gc", help="Report storage watermarks and collect stale scratch.")
    mode = p_gc.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Delete nothing (default).")
    mode.add_argument("--apply", action="store_true", help="Delete eligible directories.")
    p_gc.add_argument(
        "--root",
        type=Path,
        action="append",
        default=[],
        help="Local scratch root to sweep (repeat; default: the system temp directory).",
    )
    p_gc.add_argument(
        "--path",
        type=Path,
        action="append",
        default=[],
        help="Extra path to measure; it, its parents and its contents are never swept (repeat).",
    )
    p_gc.add_argument("--thin-pool", help="LVM thin pool to measure, as VG/LV.")
    p_gc.add_argument("--min-age-s", type=float, help="Idle time before a directory is stale.")
    p_gc.add_argument("--warning-pct", type=_nonnegative, default=DEFAULT_WARNING_PCT)
    p_gc.add_argument("--critical-pct", type=_nonnegative, default=DEFAULT_CRITICAL_PCT)
    p_gc.add_argument(
        "--worker",
        action="append",
        default=[],
        help="Collect on this worker daemon URL instead of locally (repeat).",
    )
    p_gc.add_argument("--worker-token-env", default="SWARMLAB_WORKER_TOKEN")
    p_gc.set_defaults(handler=_cmd_gc)

    # frontier
    p_frontier = sub.add_parser("frontier", help="Compute deterministic frontier snapshot.")
    p_frontier.add_argument("--ledger", required=True, help="Ledger root directory.")
    p_frontier.add_argument("--problem-id", required=True, help="Problem identifier.")
    p_frontier.set_defaults(handler=_cmd_frontier)

    p_resume = sub.add_parser(
        "resume", help="Restore a private round journal and list pending work."
    )
    p_resume.add_argument("--run-id", required=True)
    p_resume.add_argument("--bundle", help="Private local checkpoint directory or manifest.json.")
    p_resume.add_argument(
        "--dry-run", action="store_true", help="Validate without installing a journal."
    )
    p_resume.set_defaults(handler=_cmd_resume)

    # verify
    p_verify = sub.add_parser("verify", help="Verify one attempt via the independent Witness.")
    p_verify.add_argument("--problem", help="Path to ProblemSpec JSON.")
    p_verify.add_argument("--problem-id", help="Problem ID to load from --ledger.")
    p_verify.add_argument("--attempt", help="Path to Attempt JSON.")
    p_verify.add_argument("--repo", help="Path to local git repository.")
    p_verify.add_argument(
        "--backend",
        choices=("local", "docker", "openswarm"),
        help="Execution backend (default: local).",
    )
    p_verify.add_argument("--allow-unsandboxed-reason", help="Required reason for local backend.")
    p_verify.add_argument("--docker-image", help="Image tag for docker backend.")
    p_verify.add_argument("--anti-vacuity", help="Optional AntiVacuityConfig JSON path.")
    p_verify.add_argument("--ledger", help="Optional ledger directory to persist receipt.")
    p_verify.add_argument(
        "--require-pass",
        action="store_true",
        help="Exit nonzero when the Witness verdict is not PASS.",
    )
    p_verify.add_argument("--bundle", help="Local private recovery bundle or manifest.json.")
    p_verify.add_argument(
        "--replay-oracle",
        action="store_true",
        help="Replay sealed workspace digest-oracle verdicts offline.",
    )
    p_verify.set_defaults(handler=_cmd_verify)

    # replay
    p_replay = sub.add_parser("replay", help="Audit ledger invariants and replay frontier.")
    p_replay.add_argument("--ledger", required=True, help="Ledger root directory.")
    p_replay.add_argument("--problem-id", required=True, help="Problem identifier.")
    p_replay.set_defaults(handler=_cmd_replay)

    # export-ledger
    p_files = sub.add_parser(
        "export-ledger", help="Write a SQLite ledger back out as one JSON file per record."
    )
    p_files.add_argument("--ledger", required=True, help="Ledger root directory.")
    p_files.add_argument("--out", required=True, help="New or empty destination directory.")
    p_files.add_argument(
        "--skip-unsafe-niches",
        action="store_true",
        help="Leave out niche archives stored outside the ledger instead of failing.",
    )
    p_files.add_argument(
        "--drop-stops",
        action="store_true",
        help="Accept that patches whose quorum was stopped early can be measured again.",
    )
    p_files.set_defaults(handler=_cmd_export_ledger)

    # board
    p_board = sub.add_parser("board", help="Interact with git-native YAML task board.")
    p_board.add_argument("--root", default=".", help="Repository root containing board/tasks/.")
    board_sub = p_board.add_subparsers(dest="board_command", required=True)

    p_board_list = board_sub.add_parser("list", help="List board tasks.")
    p_board_list.add_argument("--status", choices=[s.value for s in TaskStatus])
    p_board_list.add_argument("--problem-id")
    p_board_list.add_argument("--ready", action="store_true", help="List only claimable tasks.")
    p_board_list.set_defaults(handler=_cmd_board)

    p_board_claim = board_sub.add_parser("claim", help="Claim an open task.")
    p_board_claim.add_argument("task_id")
    p_board_claim.add_argument("--by", required=True, help="Contributor ID.")
    p_board_claim.set_defaults(handler=_cmd_board)

    p_board_complete = board_sub.add_parser("complete", help="Mark a task completed.")
    p_board_complete.add_argument("task_id")
    p_board_complete.add_argument("--by", required=True, help="Contributor ID.")
    p_board_complete.set_defaults(handler=_cmd_board)

    p_board_release = board_sub.add_parser("release", help="Release a task back to open.")
    p_board_release.add_argument("task_id")
    p_board_release.set_defaults(handler=_cmd_board)

    # tickets
    p_tickets = sub.add_parser("tickets", help="Check and run planner-written work tickets.")
    tickets_sub = p_tickets.add_subparsers(dest="tickets_command", required=True)
    p_lint = tickets_sub.add_parser(
        "lint", help="Lint one complete ticket set. Exits 1 on any violation."
    )
    p_lint.add_argument("path", type=Path, help="Ticket file (JSON or YAML) or directory.")
    p_lint.add_argument(
        "--open-pr-files",
        type=Path,
        help="Files changed by open PRs: JSON list, JSON object of PR to list, or one per line.",
    )
    p_lint.add_argument(
        "--frozen-path",
        action="append",
        default=[],
        help="Freeze another file or directory. Repeatable; built-in frozen paths always apply.",
    )
    p_lint.add_argument(
        "--format", choices=("json", "text"), default="json", help="Output format (default: json)."
    )
    p_lint.set_defaults(handler=_cmd_tickets_lint)
    for action, summary in (
        ("report", "Show throughput, cost and quality metrics from the journal."),
        ("status", "Show the state and last feedback of every ticket."),
        ("stop", "Stop the run for good. No later model call, dispatch or push starts."),
    ):
        inspect = tickets_sub.add_parser(action, help=summary, description=summary)
        inspect.set_defaults(handler=_cmd_ticket_inspect)
        inspect.add_argument(
            "--run-dir", type=Path, required=True, help="Run directory with the ticket store."
        )
        if action != "stop":
            inspect.add_argument("--json", action="store_true", help="Print JSON.")
    for action, summary in (
        ("admit", "Check new tickets on their base commit and add them to a run."),
        ("requeue", "Check held or stranded draft tickets on current main and start them afresh."),
        ("run", "Write, review and batch tickets until none can start. Exits 1 if incomplete."),
    ):
        pipeline = tickets_sub.add_parser(action, help=summary, description=summary)
        pipeline.set_defaults(handler=_cmd_ticket_pipeline)
        pipeline.add_argument(
            "--run-dir", type=Path, required=True, help="Run directory. One process owns it."
        )
        pipeline.add_argument(
            "--worker-host", required=True, help="Worker for agent VMs: robot-swarm-1 to -5."
        )
        pipeline.add_argument(
            "--worker-tag", action="append", default=[], help="Tag of that worker. Repeatable."
        )
        pipeline.add_argument(
            "--repo", type=Path, required=True, help="Local mirror, at the same path on the worker."
        )
        pipeline.add_argument(
            "--stop-file", type=Path, help="File that stops the run (default: RUN_DIR/STOP)."
        )
        pipeline.add_argument(
            "--max-checks", type=_positive, default=2, help="Local check VMs at once, 1 to 5."
        )
        pipeline.add_argument(
            "--run-usd", type=_usd_cents, default="40", help="Dollar cap per run, at most 40."
        )
        pipeline.add_argument(
            "--ticket-usd", type=_usd_cents, default="4", help="Dollar cap per ticket, at most 4."
        )
        pipeline.add_argument(
            "--verifier-cmd",
            help="Jailed checker command, split like a shell does (env SWARMLAB_TICKET_VERIFIER). "
            "Use the absolute path of scripts/swarmlab_ticket_verifier.py.",
        )
        pipeline.add_argument(
            "--jail-dir",
            type=Path,
            help="Short directory for check VM jails, best on the filesystem of the guest image "
            "(default: /mnt/ramdisk/tmp if it exists, else /tmp).",
        )
        if action == "admit":
            pipeline.add_argument(
                "path", type=Path, help="Ticket file (JSON or YAML) or directory."
            )
            pipeline.add_argument(
                "--open-pr-files",
                type=Path,
                required=True,
                help="Files changed by open PRs, as for lint. Write [] for none.",
            )
            pipeline.add_argument(
                "--frozen-path",
                action="append",
                default=[],
                help="Freeze another file or directory. Repeatable.",
            )
        elif action == "requeue":
            pipeline.add_argument("ticket_id", nargs="+", help="Ticket ID.")
        else:
            pipeline.add_argument(
                "--max-agents", type=_positive, default=5, help="Writers at once, 1 to 8."
            )
            pipeline.add_argument(
                "--gate-timeout-seconds",
                type=_positive,
                default=3600,
                help="Time limit for the full gate on one batch, at most 3600.",
            )
            pipeline.add_argument(
                "--gate-cpus",
                type=_positive,
                default=4,
                help="vCPUs and parallel jobs for the full gate, 1 to 16. It gets 2 GiB per "
                "vCPU, at least 4 GiB.",
            )
            pipeline.add_argument(
                "--repository", default="wakesync/swarmlab", help="GitHub owner/name for PRs."
            )
            for role in ("writer", "strong-writer", "reviewer"):
                variable = role.replace("-", "_").upper()
                pipeline.add_argument(
                    f"--{role}-base-url",
                    help=f"Model endpoint (env SWARMLAB_TICKET_{variable}_BASE_URL, "
                    f"default {_TICKET_ROUTER_URL}).",
                )
            for role, model in (
                ("opus", "pool-claude-opus-5-6"),
                ("neon", "gemini-4-neon"),
                ("astra", "pool-gpt-6.3-astra"),
            ):
                prefix = "SWARMLAB_TICKET_" + role.upper()
                endpoint = (
                    "a Gemini chat endpoint (e.g. http://127.0.0.1:18819/openai/v1 via pool tunnel)"
                    if role == "neon"
                    else _TICKET_ROUTER_URL
                )
                pipeline.add_argument(
                    f"--{role}-base-url",
                    help=f"Override reviewer URL ({prefix}_BASE_URL). Use {model} on {endpoint}.",
                )
                pipeline.add_argument(
                    f"--{role}-api-key", help=f"Override reviewer key (prefer {prefix}_API_KEY)."
                )

    # export-trajectories
    p_export = sub.add_parser("export-trajectories", help="Export scrubbed trajectories to JSONL.")
    p_export.add_argument("--ledger", required=True, help="Ledger root directory.")
    p_export.add_argument("--problem-id", help="Optional problem filter.")
    p_export.add_argument(
        "--format",
        required=True,
        choices=("rlvr", "grpo", "dpo", "sft"),
        help="Dataset export format.",
    )
    p_export.add_argument("--out", required=True, help="Destination JSONL path.")
    p_export.add_argument(
        "--direction",
        choices=[d.value for d in MetricDirection],
        help="Metric direction override for DPO export.",
    )
    p_export.set_defaults(handler=_cmd_export_trajectories)

    # import-flashprove
    p_import = sub.add_parser(
        "import-flashprove",
        help="Import a FlashProve results.yaml baseline into a ProblemSpec / ledger.",
    )
    p_import.add_argument("--results-yaml", required=True, help="Path to results.yaml.")
    p_import.add_argument("--base-sha", required=True, help="Pinned git commit SHA.")
    p_import.add_argument("--ledger", help="Optional ledger root to save the ProblemSpec.")
    p_import.add_argument("--lock", help="Optional problem lock.json to verify.")
    p_import.add_argument("--result-id", default="cpu-verifier-inline-limbs")
    p_import.add_argument("--metric-name", default="verify_wall_candidate_j1")
    p_import.add_argument("--repo-url", default="https://github.com/wakesync/flashprove")
    p_import.add_argument("--out", help="Optional path to write ProblemSpec JSON.")
    p_import.set_defaults(handler=_cmd_import_flashprove)

    # step (Smithers sidecar JSON stdio verbs)
    p_step = sub.add_parser("step", help="JSON stdio research-loop step verbs for Smithers.")
    step_sub = p_step.add_subparsers(dest="step_command", required=True)

    p_sp = step_sub.add_parser("propose", help="Emit a JSON proposal with patch_diff_sha256.")
    p_sp.add_argument("--input", help="JSON input file (defaults to stdin).")
    p_sp.add_argument("--problem", help="Optional ProblemSpec JSON.")
    p_sp.add_argument("--ledger", help="Optional ledger root.")
    p_sp.add_argument("--patch-file", help="Path to unified diff file.")
    p_sp.add_argument("--patch", help="Inline unified diff string.")
    p_sp.add_argument("--hypothesis", help="Proposal hypothesis text.")
    p_sp.add_argument("--adapter-cmd", nargs="+", help="External command adapter argv.")
    p_sp.add_argument("--model-family", default="scripted")
    p_sp.add_argument("--model-name", default="cli-propose")
    p_sp.set_defaults(handler=_cmd_step_propose)

    p_sg = step_sub.add_parser("guard", help="Run static patch_guard and anti-vacuity checks.")
    p_sg.add_argument("--input", help="JSON input file (defaults to stdin).")
    p_sg.add_argument("--problem", help="ProblemSpec JSON path.")
    p_sg.add_argument("--ledger", help="Ledger root directory.")
    p_sg.add_argument("--anti-vacuity", help="Optional AntiVacuityConfig JSON path.")
    p_sg.set_defaults(handler=_cmd_step_guard)

    p_sw = step_sub.add_parser("witness", help="Execute independent Witness verification.")
    p_sw.add_argument("--input", help="JSON input file (defaults to stdin).")
    p_sw.add_argument("--problem", help="ProblemSpec JSON path.")
    p_sw.add_argument("--ledger", help="Ledger root directory.")
    p_sw.add_argument("--repo", required=True, help="Local git repository path.")
    p_sw.add_argument("--backend", choices=("local", "docker", "openswarm"))
    p_sw.add_argument("--allow-unsandboxed-reason", help="Required reason for local backend.")
    p_sw.add_argument("--docker-image", help="Image tag for docker backend.")
    p_sw.add_argument("--contributor-id", default="swarmlab-step")
    p_sw.add_argument("--anti-vacuity", help="Optional AntiVacuityConfig JSON path.")
    p_sw.set_defaults(handler=_cmd_step_witness)

    p_sr = step_sub.add_parser("record", help="Persist attempt, receipt, and scrubbed trajectory.")
    p_sr.add_argument("--input", help="JSON input file (defaults to stdin).")
    p_sr.add_argument("--ledger", required=True, help="Ledger root directory.")
    p_sr.add_argument("--problem", help="Optional ProblemSpec JSON path.")
    p_sr.add_argument("--contributor-id", default="swarmlab-step")
    p_sr.set_defaults(handler=_cmd_step_record)

    # telemetry
    p_tel = sub.add_parser("telemetry", help="SwarmEvent firehose bundles for DVR playback.")
    tel_sub = p_tel.add_subparsers(dest="telemetry_command", required=True)
    detail_choices = [level.value for level in DetailLevel]

    traces = sub.add_parser(
        "traces", help="Build, verify or publish a trace release."
    ).add_subparsers(required=True)
    bundle = traces.add_parser("bundle")
    bundle.add_argument("--ledger", type=Path, required=True)
    bundle.add_argument("--out", type=Path, required=True)
    bundle.add_argument("--run-id", required=True)
    scope = bundle.add_mutually_exclusive_group()
    scope.add_argument("--problem-id")
    scope.add_argument("--all-problems", action="store_true")
    bundle.add_argument("--allow-empty", action="store_true")
    bundle.add_argument("--dvr-detail-level", choices=["full", "summary_only"])
    bundle.add_argument("--telemetry-db", type=Path)
    bundle.add_argument(
        "--detail-level",
        choices=["full", "summary_only"],
        default="full",
        help="Whole release projection",
    )
    bundle.set_defaults(handler=_release, action="bundle")
    check = traces.add_parser("verify")
    check.add_argument("--bundle", type=Path, required=True)
    check.add_argument("--allow-empty", action="store_true")
    check.set_defaults(handler=_release, action="verify")
    for cmd in (bundle, check):
        cmd.add_argument(
            "--extra-secret-env",
            action="append",
            default=[],
            help="Repeat the same names on bundle, verify and publish",
        )
    for group in (tel_sub, traces):
        pub = group.add_parser(
            "publish",
            help="Upload to R2 using SWARMLAB_R2_ACCESS_KEY_ID and SWARMLAB_R2_SECRET_ACCESS_KEY",
        )
        pub.add_argument("--bundle", type=Path, required=True)
        if group is tel_sub:
            pub.add_argument("--run-id", required=True)
        else:
            pub.add_argument("--allow-empty", action="store_true")
            pub.add_argument(
                "--extra-secret-env",
                action="append",
                default=[],
                help="Repeat the same names on bundle, verify and publish",
            )
        pub.add_argument("--endpoint", required=True)
        pub.add_argument("--bucket", required=True)
        pub.add_argument("--prefix", default="")
        pub.add_argument("--region", default="auto")
        pub.add_argument("--dry-run", action="store_true")
        pub.set_defaults(handler=_release, action="publish", extra_secret_env=[])
    p_tf = tel_sub.add_parser("flush", help="Scrub and flush a run to a gzip chunk bundle.")
    p_tf.add_argument("--db", required=True, help="TelemetryStore SQLite database path.")
    p_tf.add_argument("--run-id", required=True, help="Run identifier.")
    p_tf.add_argument("--out", required=True, help="Bundle output root directory.")
    p_tf.add_argument("--detail-level", choices=detail_choices, default="summary_only")
    p_tf.add_argument("--chunk-size", type=_positive, default=5000, help="Max events per chunk.")
    p_tf.set_defaults(handler=_cmd_telemetry_flush)

    p_tv = tel_sub.add_parser("verify", help="Verify every digest in a telemetry bundle.")
    p_tv.add_argument("--bundle", required=True, help="Bundle root directory.")
    p_tv.add_argument("--run-id", required=True, help="Run identifier.")
    p_tv.set_defaults(handler=_cmd_telemetry_verify)

    p_ti = tel_sub.add_parser(
        "import-openswarm", help="Import an OpenSwarm public run export as a DVR bundle."
    )
    p_ti.add_argument("--export-dir", required=True, help="OpenSwarm run export directory.")
    p_ti.add_argument("--run-id", required=True, help="SwarmLab run identifier to assign.")
    p_ti.add_argument("--out", required=True, help="Bundle output root directory.")
    p_ti.add_argument("--detail-level", choices=detail_choices, default="summary_only")
    p_ti.set_defaults(handler=_cmd_telemetry_import_openswarm)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    try:
        tokens = sys.argv[1:] if argv is None else argv
        if len(tokens) > 4096 or any(type(t) is not str or len(t) > 131072 for t in tokens):
            parser.error("invalid or oversized arguments")
        try:
            if sum(len(t.encode()) for t in tokens) > _MAX_BYTES:
                parser.error("oversized arguments")
        except UnicodeError:
            parser.error("invalid Unicode argument")
        args = parser.parse_args(list(tokens))
    except SystemExit as exc:
        code = exc.code
        return int(code) if isinstance(code, int) else 1

    handler = getattr(args, "handler", None)
    if handler is None:
        parser.print_help()
        return 0

    try:
        if args.command == "resume" or (args.command == "verify" and args.bundle):
            try:
                return int(handler(args))
            except (OSError, sqlite3.Error):
                print("error: checkpoint filesystem operation failed", file=sys.stderr)
                return 1
        if args.command == "telemetry":
            try:
                return int(handler(args))
            except OSError:
                print("error: telemetry filesystem operation failed", file=sys.stderr)
                return 1
        if args.command == "tickets":
            # Git, worker, publisher and backend failures are all RuntimeErrors.
            try:
                return int(handler(args))
            except (OSError, RuntimeError, sqlite3.Error) as exc:
                print(f"error: {scrub_text(str(exc))[0]}", file=sys.stderr)
                return 1
        return int(handler(args))
    except (
        _CliError,
        FlashProveAdapterError,
        FrontierDeterminismError,
        LedgerError,
        ModelAdapterError,
        TaskBoardError,
        BundleVerificationError,
        OpenSwarmImportError,
        TelemetryLeakError,
        TelemetryScrubError,
        TelemetryStoreError,
        LedgerUnavailableError,
        OSError,
        ValueError,
    ) as exc:
        message = (
            validation_message("record", exc) if isinstance(exc, ValidationError) else str(exc)
        )
        print(f"error: {message}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
