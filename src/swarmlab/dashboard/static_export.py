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
- **Fail closed on leaks.** Every decoded string in the exported payload and
  the final bytes of every emitted file are scanned for local paths
  (``file:`` URIs, private home directories, Windows profile paths) and
  credential patterns. A hit raises :class:`StaticExportLeakError` and nothing
  is written. Raw ``patch_diff`` content is never exported.
- **Safe publish.** The output directory is replaced only if it is empty or a
  previous exporter-owned bundle with no symlinks and no foreign files. The new
  tree is staged in a sibling directory and swapped in with renames; if the
  swap fails the previous release is restored.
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
import os
import re
import shutil
import stat
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from swarmlab.contracts.frontier import (
    FrontierDeterminismError,
    receipt_replay_key,
    verify_frontier_determinism,
)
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
    "BUNDLE_KIND",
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
BUNDLE_KIND = "swarmlab.frontier_static_explorer"
ASSET_DIR = Path(__file__).resolve().parent / "static_explorer"
ASSET_FILES = ("index.html", "styles.css", "explorer.js")
DATA_FILE = "data/frontier.json"
MANIFEST_FILE = "manifest.json"
BUNDLE_FILES = (*ASSET_FILES, DATA_FILE)
BUNDLE_DIRS = frozenset({"data"})
MANIFEST_KEYS = frozenset({"bundle_kind", "files", "schema_version"})
VERDICT_ORDER = tuple(v.value for v in Verdict)
NEGATIVE_VERDICTS = tuple(v.value for v in Verdict if v is not Verdict.PASS)
TRUST_ALL = "all"
TRUST_VERIFIED = "verified_oracle"
MAX_TEXT_CHARS = 2000
MAX_LABEL_CHARS = 200
MAX_LIST_ITEMS = 200
TRUNCATION_MARK = " [truncated]"
DIR_MODE = 0o755
FILE_MODE = 0o644
_SHA256_HEX = re.compile(r"[0-9a-f]{64}")

# Remote web URLs are blanked before the local path patterns run, so a URL
# whose path merely contains a segment named root or home is not a host path.
# ``file:`` URIs are never blanked and always flagged.
_REMOTE_URL = re.compile(r"\bhttps?://[^\s\"'<>\\]*", re.IGNORECASE)
# A local path starts at a separator that is not glued to a word, a dot
# (relative path), a tilde, or a hyphen. Colons and other punctuation do not
# protect it, so ``error:`` followed by a home path is still flagged.
_PATH_GUARD = r"(?<![\w.~-])"
# Whitespace between a scheme word and its secret, including JSON escapes.
_GAP = r"(?:\s|\\[nrt])+"
# Literals are split so the repository hygiene lint does not flag this module.
_LEAK_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("local file URI", re.compile(r"\bfile:" + r"/", re.IGNORECASE)),
    (
        "private host path",
        re.compile(_PATH_GUARD + r"/" + r"(?:home|Users)/[A-Za-z0-9._-]+"),
    ),
    ("private host path", re.compile(_PATH_GUARD + r"/" + r"root(?:/|\b)")),
    (
        "private host path",
        re.compile(
            r"(?<![A-Za-z0-9])[A-Za-z]:[\\/]+(?:Users|Documents and Settings)(?:[\\/]|\b)",
            re.IGNORECASE,
        ),
    ),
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
    (
        "bearer token",
        re.compile(r"\bbear" + r"er" + _GAP + r"[A-Za-z0-9._~+/=-]{12,}", re.IGNORECASE),
    ),
    (
        "authorization header",
        re.compile(
            r"\bauthorization(?:\s|\\[nrt])*[:=](?:\s|\\[nrt])*(?:basic|token|digest)"
            + _GAP
            + r"[A-Za-z0-9._~+/=-]{8,}",
            re.IGNORECASE,
        ),
    ),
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
            "bundle_kind": BUNDLE_KIND,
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


def _blank_remote_urls(text: str) -> str:
    return _REMOTE_URL.sub(lambda m: " " * len(m.group(0)), text)


def scan_export_for_leaks(text: str, *, source: str = "<export>") -> list[str]:
    """Return one finding per (line, label) hit; the offending text is never echoed.

    Patterns run over the whole text, so a secret split across a newline or a
    tab (for example a bearer scheme and its token) is still caught. Remote
    ``http(s)`` URLs are blanked first; ``file:`` URIs and local paths are not.
    """
    scrubbed = _blank_remote_urls(text)
    hits: set[tuple[int, int, str]] = set()
    for order, (label, pattern) in enumerate(_LEAK_PATTERNS):
        subject = scrubbed if label == "private host path" else text
        for match in pattern.finditer(subject):
            line_number = scrubbed.count("\n", 0, match.start()) + 1
            hits.add((line_number, order, label))
    seen: set[tuple[int, str]] = set()
    findings: list[str] = []
    for line_number, _order, label in sorted(hits):
        if (line_number, label) in seen:
            continue
        seen.add((line_number, label))
        findings.append(f"{source}:{line_number}: {label}")
    return findings


def _scan_values(obj: object, path: str, findings: list[str]) -> None:
    """Scan every decoded string value before JSON escaping can hide newlines or quotes."""
    if isinstance(obj, str):
        findings.extend(scan_export_for_leaks(obj, source=path))
    elif isinstance(obj, Mapping):
        mapping = cast(Mapping[object, object], obj)
        for key in sorted(mapping, key=str):
            _scan_values(mapping[key], f"{path}.{key}", findings)
    elif isinstance(obj, (list, tuple)):
        items = cast(Sequence[object], obj)
        for index, item in enumerate(items):
            _scan_values(item, f"{path}[{index}]", findings)


def _iso(value: datetime) -> str:
    return value.astimezone(UTC).isoformat().replace("+00:00", "Z")


def _clip(text: str | None, limit: int = MAX_TEXT_CHARS) -> str | None:
    if text is None:
        return None
    if len(text) <= limit:
        return text
    return text[: limit - len(TRUNCATION_MARK)].rstrip() + TRUNCATION_MARK


def _label(text: str) -> str:
    """Bound a short display label (titles, model names, tags); never used for identity keys."""
    clipped = _clip(text, MAX_LABEL_CHARS)
    assert clipped is not None
    return clipped


def _labels(items: Sequence[str]) -> list[str]:
    out = [_label(item) for item in items[:MAX_LIST_ITEMS]]
    if len(items) > MAX_LIST_ITEMS:
        out.append(f"... {len(items) - MAX_LIST_ITEMS} more")
    return out


def _verdict_counts(receipts: Sequence[VerificationReceipt]) -> dict[str, int]:
    counts = dict.fromkeys(VERDICT_ORDER, 0)
    for receipt in receipts:
        counts[receipt.verdict.value] += 1
    return counts


def _counted_passes(
    attempts_by_id: Mapping[str, Attempt], receipts: Sequence[VerificationReceipt]
) -> dict[str, VerificationReceipt]:
    """Earliest finite PASS receipt per attempt, ordered by the canonical replay key.

    Sorting by ISO strings would misorder an exact-second timestamp after a
    fractional one in the same second (``.`` sorts before ``Z``), so the
    plotted point could diverge from the receipt the frontier actually counted.
    """
    first: dict[str, VerificationReceipt] = {}
    for receipt in sorted(receipts, key=receipt_replay_key):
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
    for receipt in sorted(counted.values(), key=receipt_replay_key):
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
    for receipt in sorted(receipts, key=receipt_replay_key):
        attempt = attempts_by_id.get(receipt.attempt_id)
        if attempt is None:
            raise StaticExportError(f"receipt {receipt.receipt_id!r} references a missing attempt")
        receipted.add(attempt.attempt_id)
        rows.append(
            {
                "allow_unsandboxed_reason": _clip(receipt.allow_unsandboxed_reason),
                "attempt_id": attempt.attempt_id,
                "changed_paths": _labels(attempt.changed_paths),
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
                "model_name": _label(attempt.model.model_name),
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
        "metric_key": _label(problem.verifier.metric_key),
        "negative_results": negative,
        "problem_id": problem.problem_id,
        "rows": rows,
        "tags": _labels(problem.tags),
        "tiers": {
            TRUST_ALL: _tier_view(snap_all, attempts_by_id, receipts),
            TRUST_VERIFIED: _tier_view(snap_verified, attempts_by_id, verified_receipts),
        },
        "title": _label(problem.title),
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
        "title": _label(title),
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


def _scan_bundle(payload: Mapping[str, Any], files: Mapping[str, bytes]) -> None:
    findings: list[str] = []
    _scan_values(payload, DATA_FILE, findings)
    for path in sorted(files):
        findings.extend(scan_export_for_leaks(files[path].decode("utf-8"), source=path))
    if findings:
        raise StaticExportLeakError("leak check failed: " + "; ".join(findings))


def _is_link(path: Path) -> bool:
    try:
        return stat.S_ISLNK(path.lstat().st_mode)
    except (FileNotFoundError, NotADirectoryError):
        return False


def _tree_entries(root: Path) -> tuple[list[str], list[str], list[str]]:
    """Walk ``root`` without following links: (files, dirs, symlinks) as posix relpaths."""
    files: list[str] = []
    dirs: list[str] = []
    links: list[str] = []

    def _raise(exc: OSError) -> None:
        raise exc

    for current, dirnames, filenames in os.walk(root, onerror=_raise, followlinks=False):
        base = Path(current)
        for name in sorted(dirnames):
            rel = (base / name).relative_to(root).as_posix()
            (links if _is_link(base / name) else dirs).append(rel)
        for name in sorted(filenames):
            rel = (base / name).relative_to(root).as_posix()
            (links if _is_link(base / name) else files).append(rel)
    return sorted(files), sorted(dirs), sorted(links)


def _load_manifest(root: Path) -> tuple[dict[str, object] | None, list[str]]:
    """Read and schema-check an exporter manifest, never following a symlink."""
    manifest_path = root / MANIFEST_FILE
    try:
        mode = manifest_path.lstat().st_mode
        if stat.S_ISLNK(mode):
            return None, [f"{MANIFEST_FILE}: is a symlink"]
        if not stat.S_ISREG(mode):
            return None, [f"{MANIFEST_FILE}: not a regular file"]
        raw = manifest_path.read_bytes()
    except FileNotFoundError:
        return None, [f"{MANIFEST_FILE}: missing"]
    except OSError as exc:
        return None, [f"{MANIFEST_FILE}: unreadable ({type(exc).__name__})"]
    try:
        loaded: object = json.loads(raw.decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        return None, [f"{MANIFEST_FILE}: not valid JSON"]
    if not isinstance(loaded, dict):
        return None, [f"{MANIFEST_FILE}: malformed"]
    manifest = cast(dict[str, object], loaded)
    problems: list[str] = []
    if manifest.get("bundle_kind") != BUNDLE_KIND:
        problems.append(f"{MANIFEST_FILE}: not a swarmlab frontier bundle")
    version = manifest.get("schema_version")
    if type(version) is not int or version != SCHEMA_VERSION:
        problems.append(f"{MANIFEST_FILE}: unsupported schema_version")
    if frozenset(manifest) != MANIFEST_KEYS:
        problems.append(f"{MANIFEST_FILE}: unexpected top-level keys")
    files_obj = manifest.get("files")
    if not isinstance(files_obj, dict):
        problems.append(f"{MANIFEST_FILE}: malformed files table")
        return None, problems
    listed = cast(dict[str, object], files_obj)
    if set(listed) != set(BUNDLE_FILES):
        problems.append(f"{MANIFEST_FILE}: file table does not match the bundle file set")
        return None, problems
    for rel in BUNDLE_FILES:
        if not _valid_entry(listed[rel]):
            problems.append(f"{rel}: malformed manifest entry")
    return (None, problems) if problems else (manifest, [])


def _valid_entry(entry: object) -> bool:
    if not isinstance(entry, dict):
        return False
    fields = cast(dict[str, object], entry)
    size = fields.get("bytes")
    digest = fields.get("sha256")
    return (
        set(fields) == {"bytes", "sha256"}
        and isinstance(size, int)
        and not isinstance(size, bool)
        and size >= 0
        and isinstance(digest, str)
        and _SHA256_HEX.fullmatch(digest) is not None
    )


def _layout_problems(root: Path) -> list[str]:
    files, dirs, links = _tree_entries(root)
    problems = [f"{rel}: symlink inside bundle" for rel in links]
    allowed_files = {*BUNDLE_FILES, MANIFEST_FILE}
    problems.extend(f"{rel}: unexpected file" for rel in files if rel not in allowed_files)
    problems.extend(f"{rel}: unexpected directory" for rel in dirs if rel not in BUNDLE_DIRS)
    return problems


def _check_replaceable(output_dir: Path) -> None:
    """Allow replacing ``output_dir`` only if it is absent, empty, or a clean prior export."""
    if _is_link(output_dir):
        raise StaticExportError("output path is a symlink")
    if not output_dir.exists():
        return
    if not output_dir.is_dir():
        raise StaticExportError("output path exists and is not a directory")
    try:
        if not any(output_dir.iterdir()):
            return
        problems = _layout_problems(output_dir)
        _manifest, manifest_problems = _load_manifest(output_dir)
    except OSError as exc:
        raise StaticExportError(f"cannot inspect output directory: {type(exc).__name__}") from exc
    problems.extend(manifest_problems)
    if problems:
        raise StaticExportError(
            "refusing to replace an output directory that is not a clean swarmlab frontier "
            "bundle: " + "; ".join(problems[:5])
        )


def _check_no_overlap(ledger_dir: Path, output_dir: Path) -> None:
    ledger = Path(os.path.realpath(ledger_dir))
    out = Path(os.path.realpath(output_dir))
    if ledger == out or ledger.is_relative_to(out) or out.is_relative_to(ledger):
        raise StaticExportError("ledger directory and output directory overlap")


def _stage(files: Mapping[str, bytes], parent: Path, name: str) -> Path:
    staging = Path(tempfile.mkdtemp(prefix=f".{name}.staging.", dir=parent))
    try:
        for rel in sorted(files):
            target = staging / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(files[rel])
            target.chmod(FILE_MODE)
        for directory in sorted({(staging / rel).parent for rel in files}, reverse=True):
            directory.chmod(DIR_MODE)
        staging.chmod(DIR_MODE)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return staging


def _publish(staging: Path, output_dir: Path) -> None:
    """Swap ``staging`` into place; the previous release survives any failure.

    The old release is moved to a sibling backup first and deleted only after
    ``staging -> output_dir`` succeeds. If that rename fails the backup is
    renamed back before the error propagates.
    """
    backup: Path | None = None
    if output_dir.exists():
        backup = Path(tempfile.mkdtemp(prefix=f".{output_dir.name}.backup.", dir=output_dir.parent))
        backup.rmdir()
        os.rename(output_dir, backup)
    try:
        os.rename(staging, output_dir)
    except BaseException:
        if backup is not None:
            os.rename(backup, output_dir)
        raise
    if backup is not None:
        shutil.rmtree(backup, ignore_errors=True)


def _install(files: Mapping[str, bytes], output_dir: Path) -> None:
    _check_replaceable(output_dir)
    try:
        output_dir.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise StaticExportError(f"cannot create output parent: {type(exc).__name__}") from exc
    try:
        staging = _stage(files, output_dir.parent, output_dir.name)
    except OSError as exc:
        raise StaticExportError(f"failed to stage export: {type(exc).__name__}") from exc
    try:
        _check_replaceable(output_dir)
        _publish(staging, output_dir)
    except OSError as exc:
        raise StaticExportError(f"failed to publish export: {type(exc).__name__}") from exc
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)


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
    as a whole, so stale files from an earlier export never survive. It must be
    absent, empty, or a clean earlier export, and must not overlap ``ledger_dir``.
    """
    out = Path(output_dir)
    _check_no_overlap(Path(ledger_dir), out)
    _check_replaceable(out)
    payload = build_frontier_payload(
        ledger_dir,
        title=title,
        problem_ids=problem_ids,
        require_security_acceptance=require_security_acceptance,
    )
    files = _render_bundle(payload)
    _scan_bundle(payload, files)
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
    """Re-check a bundle against its manifest; returns problems, never raises on bad input.

    The directory must be a real directory (not a symlink) holding exactly the
    exporter file set plus ``manifest.json``, with no symlinks anywhere. The
    manifest must be exporter-owned and list exactly :data:`BUNDLE_FILES`
    before any listed file is opened, and only those fixed paths are read.
    """
    try:
        return _verify_bundle(Path(output_dir))
    except OSError as exc:
        return [f"bundle unreadable ({type(exc).__name__})"]


def _verify_bundle(root: Path) -> list[str]:
    if _is_link(root):
        return ["bundle directory is a symlink"]
    if not root.exists():
        return ["bundle directory does not exist"]
    if not root.is_dir():
        return ["bundle path is not a directory"]
    try:
        layout = _layout_problems(root)
    except OSError as exc:
        return [f"bundle directory unreadable ({type(exc).__name__})"]
    manifest, problems = _load_manifest(root)
    problems = problems + layout
    if manifest is None or layout:
        return problems
    listed = cast(dict[str, dict[str, object]], manifest["files"])
    for rel in BUNDLE_FILES:
        target = root / rel
        if _is_link(target) or (target.exists() and not target.is_file()):
            if not any(p.startswith(f"{rel}:") for p in problems):
                problems.append(f"{rel}: not a regular file")
            continue
        try:
            data = target.read_bytes()
        except FileNotFoundError:
            problems.append(f"{rel}: missing")
            continue
        except OSError as exc:
            problems.append(f"{rel}: unreadable ({type(exc).__name__})")
            continue
        entry = listed[rel]
        if entry.get("bytes") != len(data):
            problems.append(f"{rel}: size mismatch")
        if entry.get("sha256") != hashlib.sha256(data).hexdigest():
            problems.append(f"{rel}: sha256 mismatch")
    return problems
