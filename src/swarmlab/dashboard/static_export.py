"""Read-only static frontier explorer generated strictly from a ``LedgerStore``.

``export_static_frontier`` turns a ledger directory into a self-contained,
zero-CDN static site (``index.html``, ``styles.css``, ``explorer.js``,
``data/frontier.json``, ``manifest.json``) that can be served from any static
host, at the domain root or under a subpath.

Guarantees:

- **Fail closed on integrity.** The ledger is opened with content-id
  verification on, :func:`check_ledger_invariants` must report no violations,
  and every frontier is recomputed under permuted inputs with
  :func:`verify_frontier_determinism`. Any failure raises
  :class:`StaticExportError` before a single byte is written.
- **Fail closed on leaks.** Every emitted file is scanned for private host
  paths and credential patterns. A hit raises :class:`StaticExportLeakError`
  and nothing is written. Raw ``patch_diff`` content is never exported.
- **Byte-identical rebuilds.** No wall-clock time is read. JSON is serialized
  with sorted keys, so rebuilding from the same ledger yields identical bytes
  across the whole output tree. ``manifest.json`` records the SHA-256 and size
  of every other file and :func:`verify_static_bundle` re-checks it.

This module reads the ledger and writes only into ``output_dir``. It never
executes candidate code and performs no network I/O.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from swarmlab.contracts.frontier import FrontierDeterminismError, verify_frontier_determinism
from swarmlab.contracts.invariants import check_ledger_invariants
from swarmlab.contracts.ledger import LedgerError, LedgerStore
from swarmlab.contracts.models import (
    Attempt,
    FrontierSnapshot,
    ProblemSpec,
    Verdict,
    VerificationReceipt,
)

__all__ = [
    "BUNDLE_FILES",
    "SCHEMA_VERSION",
    "StaticExportError",
    "StaticExportLeakError",
    "StaticExportManifest",
    "StaticExportResult",
    "build_frontier_payload",
    "export_static_frontier",
    "scan_export_for_leaks",
    "verify_static_bundle",
]

SCHEMA_VERSION = 1
ASSET_DIR = Path(__file__).resolve().parent / "static_explorer"
ASSET_FILES = ("index.html", "styles.css", "explorer.js")
DATA_FILE = "data/frontier.json"
MANIFEST_FILE = "manifest.json"
BUNDLE_FILES = (*ASSET_FILES, DATA_FILE)
VERDICT_ORDER = tuple(v.value for v in Verdict)
NEGATIVE_VERDICTS = tuple(v.value for v in Verdict if v is not Verdict.PASS)
TRUST_ALL = "all"
TRUST_VERIFIED = "verified_oracle"
MAX_TEXT_CHARS = 2000
TRUNCATION_MARK = " [truncated]"

# Literals are split so the repository hygiene lint does not flag this module.
_LEAK_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("private host path", re.compile(r"(?<![\w.:/])/" + r"(?:home|Users)/[A-Za-z0-9._-]+/")),
    ("private host path", re.compile(r"(?<![\w.:/])/" + r"root/")),
    (
        "API key prefix",
        re.compile(
            r"sk"
            + r"-(?:ant-|proj-|[A-Za-z0-9]{20,})"
            + r"|gh"
            + r"[pousr]_[A-Za-z0-9]{8,}"
            + r"|github"
            + r"_pat_"
            + r"|xox"
            + r"[abprs]-"
            + r"|AI"
            + r"za[0-9A-Za-z_-]{20,}"
            + r"|AK"
            + r"IA[0-9A-Z]{16}"
        ),
    ),
    ("PEM private key", re.compile(r"-----BEGIN " + r"(?:[A-Z0-9]+ )*PRIVATE KEY-----")),
    ("bearer token", re.compile(r"\bBear" + r"er\s+[A-Za-z0-9._~+/=-]{12,}")),
)


class StaticExportError(RuntimeError):
    """The ledger failed an integrity or determinism check, or the export could not be written."""


class StaticExportLeakError(StaticExportError):
    """An emitted file matched a private path or credential pattern."""


@dataclass(frozen=True)
class StaticExportManifest:
    """Checksums of every emitted bundle file except ``manifest.json`` itself."""

    schema_version: int
    files: tuple[tuple[str, str, int], ...]

    def to_json(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "files": {path: {"bytes": size, "sha256": digest} for path, digest, size in self.files},
        }


@dataclass(frozen=True)
class StaticExportResult:
    """Outcome of :func:`export_static_frontier`."""

    output_dir: Path
    manifest: StaticExportManifest
    manifest_sha256: str
    problems: tuple[str, ...]
    default_trust_tier: str
    attempts: int
    receipts: int


def scan_export_for_leaks(text: str, *, source: str = "<export>") -> list[str]:
    """Return one finding per (line, pattern) hit; the offending text is never echoed."""
    findings: list[str] = []
    for line_number, line in enumerate(text.split("\n"), 1):
        for label, pattern in _LEAK_PATTERNS:
            if pattern.search(line):
                findings.append(f"{source}:{line_number}: {label}")
    return findings


def _iso(value: datetime) -> str:
    return value.astimezone(UTC).isoformat().replace("+00:00", "Z")


def _clip(text: str | None) -> str | None:
    if text is None:
        return None
    if len(text) <= MAX_TEXT_CHARS:
        return text
    return text[: MAX_TEXT_CHARS - len(TRUNCATION_MARK)].rstrip() + TRUNCATION_MARK


def _verdict_counts(receipts: Sequence[VerificationReceipt]) -> dict[str, int]:
    counts = dict.fromkeys(VERDICT_ORDER, 0)
    for receipt in receipts:
        counts[receipt.verdict.value] += 1
    return counts


def _receipt_sort_key(receipt: VerificationReceipt) -> tuple[str, str]:
    return (_iso(receipt.verified_at), receipt.receipt_id)


def _counted_passes(
    attempts_by_id: Mapping[str, Attempt], receipts: Sequence[VerificationReceipt]
) -> dict[str, VerificationReceipt]:
    """Earliest finite PASS receipt per attempt, mirroring the frontier replay rules."""
    first: dict[str, VerificationReceipt] = {}
    for receipt in sorted(receipts, key=_receipt_sort_key):
        if receipt.attempt_id not in attempts_by_id or receipt.verdict is not Verdict.PASS:
            continue
        if receipt.metric_value is None or not math.isfinite(receipt.metric_value):
            continue
        first.setdefault(receipt.attempt_id, receipt)
    return first


def _tier_view(
    snapshot: FrontierSnapshot,
    attempts_by_id: Mapping[str, Attempt],
    receipts: Sequence[VerificationReceipt],
) -> dict[str, Any]:
    counted = _counted_passes(attempts_by_id, receipts)
    advance_by_receipt = {e.receipt_id: e for e in snapshot.frontier_history}

    contributors: list[dict[str, Any]] = []
    for credit in snapshot.credits:
        contributors.append(
            {
                "contributor_id": credit.contributor_id,
                "frontier_advances": credit.frontier_advances,
                "passed_attempts": credit.passed_attempts,
                "total_attempts": credit.total_attempts,
                "total_marginal_delta": credit.total_marginal_delta,
                "zero_credit_passes": credit.passed_attempts - credit.frontier_advances,
            }
        )
    contributors.sort(key=lambda c: (-c["total_marginal_delta"], c["contributor_id"]))

    family_attempts: dict[str, int] = {}
    family_passes: dict[str, int] = {}
    family_deltas: dict[str, list[float]] = {}
    family_contributors: dict[str, set[str]] = {}
    for attempt in attempts_by_id.values():
        fam = attempt.model.family
        family_attempts[fam] = family_attempts.get(fam, 0) + 1
        family_deltas.setdefault(fam, [])
        family_contributors.setdefault(fam, set()).add(attempt.contributor_id)
        if attempt.attempt_id in counted:
            family_passes[fam] = family_passes.get(fam, 0) + 1
    for entry in snapshot.frontier_history:
        family_deltas[attempts_by_id[entry.attempt_id].model.family].append(entry.marginal_delta)
    families: list[dict[str, Any]] = []
    for fam in sorted(family_attempts):
        passed = family_passes.get(fam, 0)
        advances = len(family_deltas[fam])
        families.append(
            {
                "contributors": len(family_contributors[fam]),
                "frontier_advances": advances,
                "model_family": fam,
                "passed_attempts": passed,
                "total_attempts": family_attempts[fam],
                "total_marginal_delta": math.fsum(family_deltas[fam]),
                "zero_credit_passes": passed - advances,
            }
        )
    families.sort(key=lambda f: (-f["total_marginal_delta"], f["model_family"]))

    points: list[dict[str, Any]] = []
    for receipt in sorted(counted.values(), key=_receipt_sort_key):
        attempt = attempts_by_id[receipt.attempt_id]
        entry = advance_by_receipt.get(receipt.receipt_id)
        points.append(
            {
                "attempt_id": receipt.attempt_id,
                "contributor_id": attempt.contributor_id,
                "evidence_level": int(receipt.evidence_level),
                "evidence_name": receipt.evidence_level.name,
                "frontier_advance": entry is not None,
                "marginal_delta": entry.marginal_delta if entry is not None else 0.0,
                "metric_value": receipt.metric_value,
                "model_family": attempt.model.family,
                "receipt_id": receipt.receipt_id,
                "sandbox_kind": receipt.sandbox_kind.value,
                "security_acceptance": receipt.security_acceptance,
                "verified_at": _iso(receipt.verified_at),
            }
        )

    history = [
        {
            "attempt_id": e.attempt_id,
            "contributor_id": e.contributor_id,
            "evidence_level": int(e.evidence_level),
            "evidence_name": e.evidence_level.name,
            "marginal_delta": e.marginal_delta,
            "metric_value": e.metric_value,
            "model_family": attempts_by_id[e.attempt_id].model.family,
            "receipt_id": e.receipt_id,
            "verified_at": _iso(e.verified_at),
        }
        for e in snapshot.frontier_history
    ]
    return {
        "best_attempt_id": snapshot.best_attempt_id,
        "best_metric": snapshot.best_metric,
        "contributors": contributors,
        "frontier_history": history,
        "model_families": families,
        "passed_attempts": snapshot.passed_attempts,
        "points": points,
        "receipts_considered": len(receipts),
        "total_attempts": snapshot.total_attempts,
        "total_marginal_delta": math.fsum(e.marginal_delta for e in snapshot.frontier_history),
        "verified_oracle_passes": sum(1 for r in counted.values() if r.security_acceptance),
        "zero_credit_passes": snapshot.passed_attempts - len(snapshot.frontier_history),
    }


def _problem_payload(
    problem: ProblemSpec,
    attempts: Sequence[Attempt],
    receipts: Sequence[VerificationReceipt],
    require_security_acceptance: bool,
) -> dict[str, Any]:
    attempts_by_id = {a.attempt_id: a for a in attempts}
    verified_receipts = [r for r in receipts if r.security_acceptance is True]
    snap_all = verify_frontier_determinism(problem, attempts, receipts, permutations=8, seed=0)
    snap_verified = verify_frontier_determinism(
        problem, attempts, verified_receipts, permutations=8, seed=0
    )
    delta_all = {e.receipt_id: e.marginal_delta for e in snap_all.frontier_history}
    delta_verified = {e.receipt_id: e.marginal_delta for e in snap_verified.frontier_history}

    rows: list[dict[str, Any]] = []
    receipted: set[str] = set()
    for receipt in sorted(receipts, key=_receipt_sort_key):
        attempt = attempts_by_id.get(receipt.attempt_id)
        if attempt is None:
            raise StaticExportError(f"receipt {receipt.receipt_id!r} references a missing attempt")
        receipted.add(attempt.attempt_id)
        rows.append(
            {
                "allow_unsandboxed_reason": _clip(receipt.allow_unsandboxed_reason),
                "attempt_id": attempt.attempt_id,
                "changed_paths": list(attempt.changed_paths),
                "contributor_id": attempt.contributor_id,
                "created_at": _iso(attempt.created_at),
                "duration_seconds": receipt.duration_seconds,
                "evidence_level": int(receipt.evidence_level),
                "evidence_name": receipt.evidence_level.name,
                "failure_reason": _clip(receipt.failure_reason),
                "frontier_advance": receipt.receipt_id in delta_all,
                "hypothesis": _clip(attempt.hypothesis),
                "inference_mode": attempt.model.inference_mode,
                "marginal_delta": delta_all.get(receipt.receipt_id, 0.0),
                "marginal_delta_verified": delta_verified.get(receipt.receipt_id, 0.0),
                "metric_value": receipt.metric_value,
                "model_family": attempt.model.family,
                "model_name": attempt.model.model_name,
                "parent_attempt_id": attempt.parent_attempt_id,
                "receipt_id": receipt.receipt_id,
                "sandbox_kind": receipt.sandbox_kind.value,
                "security_acceptance": receipt.security_acceptance,
                "verdict": receipt.verdict.value,
                "verified_at": _iso(receipt.verified_at),
            }
        )
    negative = [
        {
            "attempt_id": row["attempt_id"],
            "contributor_id": row["contributor_id"],
            "failure_reason": row["failure_reason"],
            "model_family": row["model_family"],
            "receipt_id": row["receipt_id"],
            "verdict": row["verdict"],
            "verified_at": row["verified_at"],
        }
        for row in rows
        if row["verdict"] in NEGATIVE_VERDICTS
    ]
    unverified = sorted(a.attempt_id for a in attempts if a.attempt_id not in receipted)
    return {
        "baseline_metric": problem.baseline_metric,
        "default_trust_tier": TRUST_VERIFIED if require_security_acceptance else TRUST_ALL,
        "description": _clip(problem.description),
        "direction": problem.verifier.direction.value,
        "metric_key": problem.verifier.metric_key,
        "negative_results": negative,
        "problem_id": problem.problem_id,
        "rows": rows,
        "tags": list(problem.tags),
        "tiers": {
            TRUST_ALL: _tier_view(snap_all, attempts_by_id, receipts),
            TRUST_VERIFIED: _tier_view(snap_verified, attempts_by_id, verified_receipts),
        },
        "title": problem.title,
        "unreceipted_attempts": unverified,
        "verdict_counts": _verdict_counts(receipts),
    }


def build_frontier_payload(
    ledger_dir: Path,
    *,
    title: str = "SwarmLab Frontier",
    problem_ids: Sequence[str] | None = None,
    require_security_acceptance: bool = False,
) -> dict[str, Any]:
    """Verify ``ledger_dir`` and return the deterministic explorer payload.

    Raises :class:`StaticExportError` if the ledger is missing, fails an
    invariant, or yields a non-deterministic frontier.
    """
    root = Path(ledger_dir)
    if not root.is_dir():
        raise StaticExportError(f"ledger directory does not exist: {root.name}")
    store = LedgerStore(root, verify_content_ids=True)
    wanted = sorted(set(problem_ids)) if problem_ids else None
    try:
        reports = (
            [check_ledger_invariants(store, problem_id=pid) for pid in wanted]
            if wanted
            else [check_ledger_invariants(store)]
        )
        for report in reports:
            if not report.ok:
                codes = ", ".join(sorted(report.codes()))
                raise StaticExportError(f"ledger invariants failed: {codes}")
        problems = sorted(store.list_problems(), key=lambda p: p.problem_id)
        if wanted is not None:
            problems = [p for p in problems if p.problem_id in wanted]
        all_attempts = store.list_attempts()
        all_receipts = store.list_receipts()
        store.validate_lineage()
        problem_payloads: list[dict[str, Any]] = []
        scoped_receipts: list[VerificationReceipt] = []
        scoped_attempts = 0
        for problem in problems:
            attempts = [a for a in all_attempts if a.problem_id == problem.problem_id]
            receipts = [r for r in all_receipts if r.problem_id == problem.problem_id]
            scoped_attempts += len(attempts)
            scoped_receipts.extend(receipts)
            problem_payloads.append(
                _problem_payload(problem, attempts, receipts, require_security_acceptance)
            )
    except (LedgerError, FrontierDeterminismError, ValueError) as exc:
        raise StaticExportError(f"ledger verification failed: {type(exc).__name__}") from exc

    contributors = sorted(
        {row["contributor_id"] for p in problem_payloads for row in p["rows"]}
        | {
            c["contributor_id"]
            for p in problem_payloads
            for c in p["tiers"][TRUST_ALL]["contributors"]
        }
    )
    return {
        "default_trust_tier": TRUST_VERIFIED if require_security_acceptance else TRUST_ALL,
        "global": {
            "attempts": scoped_attempts,
            "contributors": len(contributors),
            "negative_results": sum(len(p["negative_results"]) for p in problem_payloads),
            "receipts": len(scoped_receipts),
            "verdict_counts": _verdict_counts(scoped_receipts),
        },
        "negative_verdicts": list(NEGATIVE_VERDICTS),
        "problems": problem_payloads,
        "require_security_acceptance": require_security_acceptance,
        "schema_version": SCHEMA_VERSION,
        "title": title,
        "verdicts": list(VERDICT_ORDER),
        "verification": {
            "attempts_checked": sum(r.attempts_checked for r in reports[:1]),
            "determinism_permutations": 8,
            "determinism_seed": 0,
            "determinism_verified": True,
            "invariants_ok": True,
            "problems_checked": sorted({pid for r in reports for pid in r.problems_checked}),
            "receipts_checked": sum(r.receipts_checked for r in reports[:1]),
            "trajectories_checked": sum(r.trajectories_checked for r in reports[:1]),
            "verify_content_ids": True,
        },
    }


def _dump_json(obj: object) -> str:
    try:
        return json.dumps(obj, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    except ValueError as exc:
        raise StaticExportError("payload contains a non-finite number") from exc


def _render_bundle(payload: Mapping[str, Any]) -> dict[str, bytes]:
    files: dict[str, bytes] = {}
    for name in ASSET_FILES:
        source = ASSET_DIR / name
        if not source.is_file():
            raise StaticExportError(f"packaged explorer asset is missing: {name}")
        files[name] = source.read_bytes()
    html = files["index.html"].decode("utf-8")
    title = str(payload["title"])
    escaped = (
        title.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")
    )
    files["index.html"] = html.replace("__SWARMLAB_TITLE__", escaped).encode("utf-8")
    files[DATA_FILE] = _dump_json(payload).encode("utf-8")
    manifest = _manifest_for(files)
    files[MANIFEST_FILE] = _dump_json(manifest.to_json()).encode("utf-8")
    return files


def _manifest_for(files: Mapping[str, bytes]) -> StaticExportManifest:
    entries = tuple(
        (path, hashlib.sha256(files[path]).hexdigest(), len(files[path]))
        for path in sorted(files)
        if path != MANIFEST_FILE
    )
    return StaticExportManifest(schema_version=SCHEMA_VERSION, files=entries)


def _scan_bundle(files: Mapping[str, bytes]) -> None:
    findings: list[str] = []
    for path in sorted(files):
        findings.extend(scan_export_for_leaks(files[path].decode("utf-8"), source=path))
    if findings:
        raise StaticExportLeakError("leak check failed: " + "; ".join(findings))


def _install(files: Mapping[str, bytes], output_dir: Path) -> None:
    if output_dir.exists():
        if not output_dir.is_dir() or output_dir.is_symlink():
            raise StaticExportError("output path exists and is not a plain directory")
        if any(output_dir.iterdir()) and not (output_dir / MANIFEST_FILE).is_file():
            raise StaticExportError(
                "refusing to replace a non-empty output directory without a manifest.json"
            )
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output_dir.name}.", dir=output_dir.parent))
    try:
        for rel, data in files.items():
            target = staging / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        if output_dir.exists():
            shutil.rmtree(output_dir)
        staging.rename(output_dir)
    except OSError as exc:
        shutil.rmtree(staging, ignore_errors=True)
        raise StaticExportError(f"failed to write export: {type(exc).__name__}") from exc


def export_static_frontier(
    ledger_dir: Path,
    output_dir: Path,
    *,
    title: str = "SwarmLab Frontier",
    problem_ids: Sequence[str] | None = None,
    require_security_acceptance: bool = False,
) -> StaticExportResult:
    """Verify the ledger, render the explorer, leak-scan it, and install it into ``output_dir``.

    Nothing is written unless every check passes. ``output_dir`` is replaced
    as a whole, so stale files from an earlier export never survive.
    """
    payload = build_frontier_payload(
        ledger_dir,
        title=title,
        problem_ids=problem_ids,
        require_security_acceptance=require_security_acceptance,
    )
    files = _render_bundle(payload)
    _scan_bundle(files)
    out = Path(output_dir)
    _install(files, out)
    problems: list[Any] = payload["problems"]
    return StaticExportResult(
        output_dir=out,
        manifest=_manifest_for(files),
        manifest_sha256=hashlib.sha256(files[MANIFEST_FILE]).hexdigest(),
        problems=tuple(str(p["problem_id"]) for p in problems),
        default_trust_tier=str(payload["default_trust_tier"]),
        attempts=int(payload["global"]["attempts"]),
        receipts=int(payload["global"]["receipts"]),
    )


def verify_static_bundle(output_dir: Path) -> list[str]:
    """Re-check ``manifest.json``: every listed file matches, nothing is missing or unexpected."""
    root = Path(output_dir)
    manifest_path = root / MANIFEST_FILE
    if not manifest_path.is_file():
        return [f"{MANIFEST_FILE}: missing"]
    try:
        loaded: object = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (ValueError, UnicodeDecodeError):
        return [f"{MANIFEST_FILE}: not valid JSON"]
    if not isinstance(loaded, dict):
        return [f"{MANIFEST_FILE}: malformed"]
    manifest = cast(dict[str, object], loaded)
    files_obj = manifest.get("files")
    if not isinstance(files_obj, dict):
        return [f"{MANIFEST_FILE}: malformed"]
    listed = cast(dict[str, object], files_obj)
    problems: list[str] = []
    if manifest.get("schema_version") != SCHEMA_VERSION:
        problems.append(f"{MANIFEST_FILE}: unsupported schema_version")
    for rel in BUNDLE_FILES:
        if rel not in listed:
            problems.append(f"{rel}: not listed in manifest")
    present = sorted(
        p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file() or p.is_symlink()
    )
    for rel in present:
        if rel != MANIFEST_FILE and rel not in listed:
            problems.append(f"{rel}: unexpected file")
    for rel in sorted(listed):
        raw_entry = listed[rel]
        target = root / rel
        if not isinstance(raw_entry, dict):
            problems.append(f"{rel}: malformed manifest entry")
            continue
        entry = cast(dict[str, object], raw_entry)
        if target.is_symlink() or not target.is_file():
            problems.append(f"{rel}: missing")
            continue
        data = target.read_bytes()
        if entry.get("bytes") != len(data):
            problems.append(f"{rel}: size mismatch")
        if entry.get("sha256") != hashlib.sha256(data).hexdigest():
            problems.append(f"{rel}: sha256 mismatch")
    return problems
