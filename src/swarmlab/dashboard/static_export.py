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
  complete, clean previous exporter-owned bundle with no symlinks, no missing
  or non-regular assets, and no foreign files. The new tree is staged in a
  sibling directory and switched into place with a single atomic directory
  exchange (``renameat2`` ``RENAME_EXCHANGE`` on Linux, ``renamex_np``
  ``RENAME_SWAP`` on macOS) so readers never observe an absent output path.
- **One schema version per bundle.** ``data/frontier.json``, the viewer's
  ``EXPECTED_SCHEMA_VERSION`` and the manifest must all equal
  :data:`SCHEMA_VERSION`, and ``index.html`` loads ``explorer.js?v=<token>``
  with a token derived from the schema version and the script's hash. The
  exporter refuses to write a mismatched bundle and :func:`verify_static_bundle`
  reports one. The viewer refuses any other data version rather than rendering
  it partially.
- **Byte-identical rebuilds.** No wall-clock time is read. JSON is serialized
  with sorted keys, so rebuilding from the same ledger yields identical bytes
  across the whole output tree. ``manifest.json`` records the SHA-256 and size
  of every other file and :func:`verify_static_bundle` re-checks it.
- **Key trust is stated.** With ``trusted_pubkeys`` every PASS must be signed by one of those
  Witness keys, or the export is refused. Without it a signature by any key counts, so
  ``verification.keys_pinned`` is false. If the ledger then holds evidence above ``LIMITED``,
  ``verification.unpinned_warning`` and a banner on the page say that nobody vouched for the keys.
- **Optional loss-curve view.** With ``loss_curve_dir`` and ``loss_curve_codec`` the bundle
  also holds ``loss-curve/`` with the verified page, its JSON and the decision inbox. All
  three files are present and in the manifest, or none is. See
  :mod:`swarmlab.dashboard.loss_curve` for what is verified.
- **Optional mission document.** With ``mission_path`` and ``mission_codec`` the bundle also
  holds ``data/mission.json``. It must be canonical ``swarmlab.mission.v1`` that passes the
  public leak gate. Readers that do not know the file can ignore it, so the schema version stays
  the same. Such a bundle is public, so its explorer page and data pass the same leak gate and
  its loss-curve view always has an empty decision inbox.

This module reads the ledger and writes only into ``output_dir``. It never
executes candidate code and performs no network I/O.
"""

from __future__ import annotations

import contextlib
import ctypes
import errno
import hashlib
import json
import math
import os
import re
import shutil
import stat
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol, cast

from swarmlab.contracts import mission_control
from swarmlab.contracts.atomic import atomic_place_new as _atomic_place_new
from swarmlab.contracts.frontier import (
    FrontierDeterminismError,
    receipt_replay_key,
    verify_frontier_determinism,
)
from swarmlab.contracts.invariants import (
    TrustedPubkeys,
    check_ledger_invariants,
    receipt_binding_matches,
)
from swarmlab.contracts.ledger import LedgerError, LedgerStore
from swarmlab.contracts.mission_control import MAX_MISSION_BYTES, PublicLeakError
from swarmlab.contracts.models import (
    Attempt,
    EvidenceLevel,
    FrontierSnapshot,
    ProblemSpec,
    Verdict,
    VerificationReceipt,
    receipt_evidence_supported,
)
from swarmlab.dashboard.bounded_io import exists_at, open_directory, read_at, read_regular_fd
from swarmlab.dashboard.loss_curve import (
    LossCurveCodec,
    LossCurveError,
    LossCurveView,
    check_public_files,
    loads_strict,
    read_public_view,
    read_view,
    verify_view,
)

__all__ = [
    "BUNDLE_FILES",
    "BUNDLE_KIND",
    "LOSS_CURVE_FILES",
    "MISSION_FILE",
    "REPLACEABLE_SCHEMA_VERSIONS",
    "SCHEMA_VERSION",
    "MissionCodec",
    "StaticExportError",
    "StaticExportLeakError",
    "StaticExportManifest",
    "StaticExportResult",
    "asset_version",
    "build_frontier_payload",
    "export_static_frontier",
    "publish_new_directory",
    "scan_export_for_leaks",
    "verify_static_bundle",
]

# Schema 2 adds ``is_verified_oracle`` to every row and point and makes the
# viewer refuse any other version. Bump it whenever the viewer starts depending
# on a payload field an older exporter did not write.
SCHEMA_VERSION = 2
# A clean bundle written by an earlier exporter may be replaced in place, but it
# never verifies as current and the viewer refuses to render it.
REPLACEABLE_SCHEMA_VERSIONS = frozenset({1, SCHEMA_VERSION})
ASSET_VERSION_TOKEN = "__SWARMLAB_ASSET_VERSION__"
_JS_SCHEMA_DECL = re.compile(r"\bvar EXPECTED_SCHEMA_VERSION = (\d+);")
BUNDLE_KIND = "swarmlab.frontier_static_explorer"
ASSET_DIR = Path(__file__).resolve().parent / "static_explorer"
ASSET_FILES = ("index.html", "styles.css", "explorer.js")
DATA_FILE = "data/frontier.json"
MISSION_FILE = "data/mission.json"
MANIFEST_FILE = "manifest.json"
BUNDLE_FILES = (*ASSET_FILES, DATA_FILE)
LOSS_CURVE_DIR = "loss-curve"
LOSS_CURVE_PAGE = f"{LOSS_CURVE_DIR}/index.html"
LOSS_CURVE_JSON = f"{LOSS_CURVE_DIR}/dashboard.json"
LOSS_CURVE_INBOX = f"{LOSS_CURVE_DIR}/decision-inbox.json"
LOSS_CURVE_FILES = (LOSS_CURVE_PAGE, LOSS_CURVE_JSON, LOSS_CURVE_INBOX)
MAX_BUNDLE_FILE_BYTES = 256 * 1024 * 1024
MANIFEST_KEYS = frozenset({"bundle_kind", "files", "schema_version"})
_AT_FDCWD = -100
_LINUX_RENAME_EXCHANGE = 2
_DARWIN_RENAME_SWAP = 0x00000002
_OPEN_NOFOLLOW_FLAGS = (
    os.O_RDONLY
    | (os.O_NOFOLLOW if sys.platform != "win32" else 0)
    | (os.O_NONBLOCK if sys.platform != "win32" else 0)
)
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


class MissionCodec(Protocol):
    """The part of ``swarmlab.contracts.mission_control`` that the export needs.

    ``parse_mission_document`` must validate the schema and run the public leak gate.
    """

    def parse_mission_document(
        self, raw: str | bytes, *, check_public_safe: bool = True
    ) -> Any: ...

    def canonical_mission_bytes(self, doc: Any) -> bytes: ...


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


def _is_verified_oracle(
    receipt: VerificationReceipt,
    problem: ProblemSpec,
    attempt: Attempt | None,
    trusted_pubkeys: TrustedPubkeys | None,
) -> bool:
    return (
        attempt is not None
        and receipt_binding_matches(receipt, problem, attempt)
        and receipt.verdict is Verdict.PASS
        and receipt.security_acceptance is True
        and receipt.evidence_level == EvidenceLevel.VERIFIED_ORACLE
        and receipt_evidence_supported(receipt, trusted_pubkeys=trusted_pubkeys)
    )


def _unpinned_warning(
    receipts: Sequence[VerificationReceipt], trusted_pubkeys: TrustedPubkeys | None
) -> str | None:
    count = sum(r.evidence_level > EvidenceLevel.LIMITED for r in receipts)
    if trusted_pubkeys is not None or not count:
        return None
    return (
        f"Witness keys are not pinned. Receipts above E2 LIMITED: {count}. Their signatures are "
        "valid, but no signature was checked against a trusted key. They are only as trustworthy "
        "as whoever can write the ledger."
    )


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
    verified_oracle_attempts: int,
    verified_ids: frozenset[str],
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
                "is_verified_oracle": receipt.receipt_id in verified_ids,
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
        "verified_oracle_passes": verified_oracle_attempts,
        "zero_credit_passes": snapshot.passed_attempts - len(snapshot.frontier_history),
    }


def _problem_payload(
    problem: ProblemSpec,
    attempts: Sequence[Attempt],
    receipts: Sequence[VerificationReceipt],
    require_security_acceptance: bool,
    trusted_pubkeys: TrustedPubkeys | None = None,
) -> dict[str, Any]:
    attempts_by_id = {a.attempt_id: a for a in attempts}
    # Signature checks are slow, so each receipt is judged once.
    verified_receipts = [
        r
        for r in receipts
        if _is_verified_oracle(r, problem, attempts_by_id.get(r.attempt_id), trusted_pubkeys)
    ]
    verified_ids = frozenset(r.receipt_id for r in verified_receipts)
    # One definition for both tiers: attempts with at least one finite verified
    # oracle PASS receipt. Counting E4 among the All tier's earliest passes
    # instead would read 0 there and 1 in the Verified tier when a limited PASS
    # is later replayed at E4.
    verified_oracle_attempts = len(_counted_passes(attempts_by_id, verified_receipts))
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
                "is_verified_oracle": receipt.receipt_id in verified_ids,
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
            TRUST_ALL: _tier_view(
                snap_all, attempts_by_id, receipts, verified_oracle_attempts, verified_ids
            ),
            TRUST_VERIFIED: _tier_view(
                snap_verified,
                attempts_by_id,
                verified_receipts,
                verified_oracle_attempts,
                verified_ids,
            ),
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
    trusted_pubkeys: TrustedPubkeys | None = None,
) -> dict[str, Any]:
    """Verify ``ledger_dir`` and return the deterministic explorer payload.

    Raises :class:`StaticExportError` if the ledger is missing, fails an
    invariant, or yields a non-deterministic frontier. ``trusted_pubkeys`` pins the
    Witness keys, so a PASS that none of them signed also fails an invariant.
    """
    root = Path(ledger_dir)
    if not root.is_dir():
        raise StaticExportError(f"ledger directory does not exist: {root.name}")
    store = LedgerStore(root, verify_content_ids=True)
    wanted = sorted(set(problem_ids)) if problem_ids else None
    try:
        reports = (
            [
                check_ledger_invariants(store, problem_id=pid, trusted_pubkeys=trusted_pubkeys)
                for pid in wanted
            ]
            if wanted
            else [check_ledger_invariants(store, trusted_pubkeys=trusted_pubkeys)]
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
                _problem_payload(
                    problem, attempts, receipts, require_security_acceptance, trusted_pubkeys
                )
            )
    except (LedgerError, FrontierDeterminismError, ValueError) as exc:
        raise StaticExportError(f"ledger verification failed: {type(exc).__name__}") from None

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
            "keys_pinned": bool(trusted_pubkeys),
            "problems_checked": sorted({pid for r in reports for pid in r.problems_checked}),
            "receipts_checked": sum(r.receipts_checked for r in reports[:1]),
            "trajectories_checked": sum(r.trajectories_checked for r in reports[:1]),
            "unpinned_warning": _unpinned_warning(scoped_receipts, trusted_pubkeys),
            "verify_content_ids": True,
        },
    }


def _dump_json(obj: object) -> str:
    try:
        return json.dumps(obj, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    except ValueError:
        raise StaticExportError("payload contains a non-finite number") from None


_MAIN_TAG = '<main id="main">'


def _render_bundle(
    payload: Mapping[str, Any],
    loss_curve: LossCurveView | None = None,
    mission: bytes | None = None,
) -> dict[str, bytes]:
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
    html = html.replace("__SWARMLAB_TITLE__", escaped)
    html = html.replace(ASSET_VERSION_TOKEN, asset_version(files["explorer.js"]))
    warning = payload["verification"]["unpinned_warning"]
    if warning is not None:
        # Fixed text and a count. Part of the page itself, so it does not depend on the script.
        if html.count(_MAIN_TAG) != 1:
            raise StaticExportError("packaged index.html has no place for the key warning")
        notice = f'<div id="key-warning" class="banner" role="note">{warning}</div>\n\n'
        html = html.replace(_MAIN_TAG, notice + _MAIN_TAG)
    files["index.html"] = html.encode("utf-8")
    files[DATA_FILE] = _dump_json(payload).encode("utf-8")
    mismatch = _consistency_problems(files)
    if mismatch:
        raise StaticExportError("bundle version mismatch: " + "; ".join(mismatch))
    if loss_curve is not None:
        files[LOSS_CURVE_PAGE] = loss_curve.page
        files[LOSS_CURVE_JSON] = loss_curve.dashboard_json
        files[LOSS_CURVE_INBOX] = loss_curve.inbox_json
    if mission is not None:
        files[MISSION_FILE] = mission
    manifest = _manifest_for(files)
    files[MANIFEST_FILE] = _dump_json(manifest.to_json()).encode("utf-8")
    for name, data in files.items():
        if len(data) > MAX_BUNDLE_FILE_BYTES:
            raise StaticExportError(f"{name}: exceeds the bundle file size limit")
    return files


def asset_version(explorer_js: bytes) -> str:
    """Cache-busting token for the viewer script: schema version plus a content hash.

    ``index.html`` loads ``explorer.js?v=<token>``, so a browser or CDN copy of an
    older viewer is never paired with newer data under the same URL.
    """
    return f"{SCHEMA_VERSION}-{hashlib.sha256(explorer_js).hexdigest()[:16]}"


def _has_tier_flags(problem: object) -> bool:
    if not isinstance(problem, dict):
        return False
    fields = cast(dict[str, object], problem)
    rows = fields.get("rows")
    tiers = fields.get("tiers")
    if not isinstance(rows, list) or not isinstance(tiers, dict):
        return False
    items: list[object] = list(cast(list[object], rows))
    for tier in cast(dict[str, object], tiers).values():
        points = cast(dict[str, object], tier).get("points") if isinstance(tier, dict) else None
        if not isinstance(points, list):
            return False
        items.extend(cast(list[object], points))
    return all(
        isinstance(item, dict)
        and isinstance(cast(dict[str, object], item).get("is_verified_oracle"), bool)
        for item in items
    )


def _consistency_problems(files: Mapping[str, bytes]) -> list[str]:
    """Reject a bundle whose viewer, page, and data do not share one schema version."""
    problems: list[str] = []
    try:
        js = files["explorer.js"].decode("utf-8")
        html = files["index.html"].decode("utf-8")
        data: object = json.loads(files[DATA_FILE].decode("utf-8"))
    except (KeyError, UnicodeDecodeError, ValueError):
        return ["bundle files are not readable as UTF-8 text and JSON"]
    declared = _JS_SCHEMA_DECL.findall(js)
    if declared != [str(SCHEMA_VERSION)]:
        problems.append("explorer.js: viewer schema version does not match the exporter")
    src = f'src="./explorer.js?v={asset_version(files["explorer.js"])}"'
    if html.count("explorer.js") != 1 or src not in html:
        problems.append("index.html: script tag is not cache-busted for this explorer.js")
    payload = cast(dict[str, object], data) if isinstance(data, dict) else {}
    version = payload.get("schema_version")
    if type(version) is not int or version != SCHEMA_VERSION:
        problems.append(f"{DATA_FILE}: unsupported schema_version")
    else:
        found = payload.get("problems")
        if not isinstance(found, list) or not all(
            _has_tier_flags(p) for p in cast(list[object], found)
        ):
            problems.append(f"{DATA_FILE}: rows or points lack is_verified_oracle")
    return problems


def _manifest_for(files: Mapping[str, bytes]) -> StaticExportManifest:
    entries = tuple(
        (path, hashlib.sha256(files[path]).hexdigest(), len(files[path]))
        for path in sorted(files)
        if path != MANIFEST_FILE
    )
    return StaticExportManifest(schema_version=SCHEMA_VERSION, files=entries)


def _check_public_page(payload: object, page: bytes) -> None:
    """Run the public leak gate on the explorer data and page. The other assets are fixed."""
    for name, content in ((DATA_FILE, payload), ("index.html", page.decode("utf-8"))):
        try:
            mission_control.assert_public_safe(content)
        except PublicLeakError as exc:
            # Holds only rule names and field paths.
            raise StaticExportLeakError(f"{name}: {exc}") from None


def _scan_bundle(
    payload: Mapping[str, Any], files: Mapping[str, bytes], *, public: bool = False
) -> None:
    findings: list[str] = []
    _scan_values(payload, DATA_FILE, findings)
    if LOSS_CURVE_JSON in files:
        _scan_values(json.loads(files[LOSS_CURVE_JSON]), LOSS_CURVE_JSON, findings)
    for path in sorted(files):
        findings.extend(scan_export_for_leaks(files[path].decode("utf-8"), source=path))
    if findings:
        raise StaticExportLeakError("leak check failed: " + "; ".join(findings))
    if public:
        _check_public_page(payload, files["index.html"])


def _read_regular_bytes(path: Path) -> bytes:
    """Read a regular file of bounded size without following a symlink."""
    fd = os.open(path, _OPEN_NOFOLLOW_FLAGS)
    try:
        return read_regular_fd(fd, MAX_BUNDLE_FILE_BYTES)
    finally:
        os.close(fd)


def _bundle_files(root: Path) -> tuple[str, ...]:
    """Files that ``root`` must hold. The loss-curve view is complete or absent."""
    with open_directory(root) as directory:
        mission = (MISSION_FILE,) if exists_at(directory, Path(MISSION_FILE).parts) else ()
        view = LOSS_CURVE_FILES if exists_at(directory, (LOSS_CURVE_DIR,)) else ()
    return (*BUNDLE_FILES, *mission, *view)


def _load_manifest(
    root: Path, accepted_versions: frozenset[int] = frozenset({SCHEMA_VERSION})
) -> tuple[dict[str, object] | None, list[str]]:
    """Read and schema-check an exporter manifest, never following a symlink."""
    manifest_path = root / MANIFEST_FILE
    try:
        raw = _read_regular_bytes(manifest_path)
    except FileNotFoundError:
        return None, [f"{MANIFEST_FILE}: missing"]
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            return None, [f"{MANIFEST_FILE}: is a symlink"]
        if exc.errno in (errno.EISDIR, errno.EINVAL):
            return None, [f"{MANIFEST_FILE}: not a regular file"]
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
    if type(version) is not int or version not in accepted_versions:
        problems.append(f"{MANIFEST_FILE}: unsupported schema_version")
    if frozenset(manifest) != MANIFEST_KEYS:
        problems.append(f"{MANIFEST_FILE}: unexpected top-level keys")
    files_obj = manifest.get("files")
    if not isinstance(files_obj, dict):
        problems.append(f"{MANIFEST_FILE}: malformed files table")
        return None, problems
    listed = cast(dict[str, object], files_obj)
    expected = _bundle_files(root)
    if set(listed) != set(expected):
        problems.append(f"{MANIFEST_FILE}: file table does not match the bundle file set")
        return None, problems
    for rel in expected:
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
    """Check ``root`` holds the exact expected dirs and regular files with no symlinks or extras."""
    bundle_files = _bundle_files(root)
    file_order = (MANIFEST_FILE, *bundle_files)
    expected_files = frozenset(file_order)
    expected_dirs = {rel.partition("/")[0] for rel in bundle_files if "/" in rel}
    problems: list[str] = []
    seen_files: set[str] = set()
    seen_dirs: set[str] = set()
    accounted: set[str] = set()

    def _scan(directory: Path, prefix: str) -> None:
        with os.scandir(directory) as it:
            entries = sorted(it, key=lambda item: item.name)
        for entry in entries:
            rel = f"{prefix}/{entry.name}" if prefix else entry.name
            mode = entry.stat(follow_symlinks=False).st_mode
            if stat.S_ISLNK(mode):
                accounted.add(rel)
                if rel == MANIFEST_FILE:
                    problems.append(f"{MANIFEST_FILE}: is a symlink")
                else:
                    problems.append(f"{rel}: symlink inside bundle")
            elif stat.S_ISDIR(mode):
                if rel in expected_dirs:
                    seen_dirs.add(rel)
                    accounted.add(rel)
                    _scan(Path(entry.path), rel)
                elif rel in expected_files:
                    accounted.add(rel)
                    problems.append(f"{rel}: not a regular file")
                else:
                    problems.append(f"{rel}: unexpected directory")
            elif stat.S_ISREG(mode):
                if rel in expected_files:
                    seen_files.add(rel)
                    accounted.add(rel)
                elif rel in expected_dirs:
                    accounted.add(rel)
                    problems.append(f"{rel}: not a directory")
                else:
                    problems.append(f"{rel}: unexpected file")
            else:
                accounted.add(rel)
                if rel in expected_files:
                    problems.append(f"{rel}: not a regular file")
                elif rel in expected_dirs:
                    problems.append(f"{rel}: not a directory")
                else:
                    problems.append(f"{rel}: unexpected non-regular entry")

    _scan(root, "")

    missing: list[str] = []
    for rel in sorted(expected_dirs):
        if rel not in seen_dirs and rel not in accounted:
            missing.append(f"{rel}: missing directory")
    for rel in file_order:
        if rel not in seen_files and rel not in accounted:
            missing.append(f"{rel}: missing")
    return missing + problems


def _check_replaceable(output_dir: Path) -> bool:
    """Allow replacing ``output_dir`` only if absent, empty, or a clean prior export.

    Returns ``True`` if ``output_dir`` already exists (empty or clean bundle) and
    ``False`` if ``output_dir`` does not exist yet.
    """
    try:
        try:
            mode = output_dir.lstat().st_mode
        except FileNotFoundError:
            return False
        except NotADirectoryError as exc:
            raise StaticExportError(f"cannot create output parent: {type(exc).__name__}") from None
        if stat.S_ISLNK(mode):
            raise StaticExportError("output path is a symlink")
        if not stat.S_ISDIR(mode):
            raise StaticExportError("output path exists and is not a directory")
        with os.scandir(output_dir) as it:
            if next(it, None) is None:
                return True
        problems = _layout_problems(output_dir)
        if not problems:
            _manifest, manifest_problems = _load_manifest(output_dir, REPLACEABLE_SCHEMA_VERSIONS)
            problems = manifest_problems
    except StaticExportError:
        raise
    except OSError as exc:
        raise StaticExportError(f"cannot inspect output directory: {type(exc).__name__}") from None
    if problems:
        raise StaticExportError(
            "refusing to replace an output directory that is not a clean swarmlab frontier "
            "bundle: " + "; ".join(problems[:5])
        )
    return True


def _check_no_overlap(input_dir: Path, output_dir: Path, name: str = "ledger") -> None:
    try:
        source = Path(os.path.realpath(input_dir))
        out = Path(os.path.realpath(output_dir))
    except OSError as exc:
        raise StaticExportError(f"cannot resolve paths: {type(exc).__name__}") from None
    if source.is_relative_to(out) or out.is_relative_to(source):
        raise StaticExportError(f"{name} directory and output directory overlap")


def _write_new(path: Path, data: bytes) -> None:
    """Create ``path`` with ``data``. An existing file or symlink there is an error."""
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    try:
        handle = os.fdopen(fd, "wb")
    except BaseException:
        with contextlib.suppress(OSError):  # A late failure has already closed it.
            os.close(fd)
        raise
    with handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
        os.fchmod(handle.fileno(), FILE_MODE)


def _check_relative(rel: str) -> None:
    # An absolute path starts with an empty segment.
    if (
        not rel
        or "\0" in rel
        or "\\" in rel
        or Path(rel).is_absolute()
        or any(part in ("", ".", "..") for part in rel.split("/"))
    ):
        raise StaticExportError("a bundle path is not a plain relative path")


def _stage(files: Mapping[str, bytes], parent: Path, name: str) -> Path:
    for rel in files:
        _check_relative(rel)
    staging = Path(tempfile.mkdtemp(prefix=f".{name}.staging.", dir=parent))
    try:
        base = staging.resolve()
        for rel in sorted(files):
            target = staging / rel
            resolved = target.resolve()
            if resolved == base or not resolved.is_relative_to(base):
                raise StaticExportError("a bundle path leaves the staging directory")
            target.parent.mkdir(parents=True, exist_ok=True)
            _write_new(target, files[rel])
        parents = {parent for rel in files for parent in Path(rel).parents}
        for directory in sorted(parents, reverse=True):
            (staging / directory).chmod(DIR_MODE)
        staging.chmod(DIR_MODE)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return staging


def _atomic_exchange(first: Path, second: Path) -> None:
    """Atomically exchange two existing paths in a single kernel operation."""
    src = os.fsencode(first)
    dst = os.fsencode(second)
    if sys.platform.startswith("linux"):
        libc = ctypes.CDLL(None, use_errno=True)
        try:
            fn = libc.renameat2
        except AttributeError as exc:
            raise OSError(errno.ENOTSUP, "renameat2 unavailable in libc") from exc
        fn.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
        fn.restype = ctypes.c_int
        ctypes.set_errno(0)
        rc = int(fn(_AT_FDCWD, src, _AT_FDCWD, dst, _LINUX_RENAME_EXCHANGE))
    elif sys.platform == "darwin":
        libc = ctypes.CDLL(None, use_errno=True)
        try:
            fn = libc.renamex_np
        except AttributeError as exc:
            raise OSError(errno.ENOTSUP, "renamex_np unavailable in libc") from exc
        fn.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
        fn.restype = ctypes.c_int
        ctypes.set_errno(0)
        rc = int(fn(src, dst, _DARWIN_RENAME_SWAP))
    else:
        raise OSError(errno.ENOTSUP, "atomic directory exchange is unsupported on this platform")
    if rc != 0:
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err), str(first), None, str(second))


def _publish(staging: Path, output_dir: Path, *, replace_existing: bool) -> None:
    """Atomically switch ``staging`` into ``output_dir`` without any gap for readers.

    When ``replace_existing`` is ``True``, ``staging`` and ``output_dir`` are
    exchanged in a single kernel operation, so ``output_dir`` is never absent
    and the previous release remains untouched if the exchange fails. After a
    successful exchange, the old release (now at ``staging``) is removed.
    """
    if replace_existing:
        _atomic_exchange(staging, output_dir)
        shutil.rmtree(staging, ignore_errors=True)
    else:
        _atomic_place_new(staging, output_dir)


def _install(files: Mapping[str, bytes], output_dir: Path) -> None:
    _check_replaceable(output_dir)
    try:
        output_dir.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise StaticExportError(f"cannot create output parent: {type(exc).__name__}") from None
    try:
        staging = _stage(files, output_dir.parent, output_dir.name)
    except OSError as exc:
        raise StaticExportError(f"failed to stage export: {type(exc).__name__}") from None
    try:
        replace_existing = _check_replaceable(output_dir)
        _publish(staging, output_dir, replace_existing=replace_existing)
    except OSError as exc:
        raise StaticExportError(f"failed to publish export: {type(exc).__name__}") from None
    finally:
        if os.path.lexists(staging):
            shutil.rmtree(staging, ignore_errors=True)


def publish_new_directory(files: Mapping[str, bytes], output_dir: Path) -> None:
    """Write ``files`` to the new directory ``output_dir`` in one step, or nothing at all."""
    if os.path.lexists(output_dir):
        raise StaticExportError("output path already exists")
    try:
        output_dir.parent.mkdir(parents=True, exist_ok=True)
        staging = _stage(files, output_dir.parent, output_dir.name)
        try:
            _atomic_place_new(staging, output_dir)
        finally:
            if os.path.lexists(staging):
                shutil.rmtree(staging, ignore_errors=True)
    except OSError as exc:
        raise StaticExportError(f"failed to publish export: {type(exc).__name__}") from None


def _check_mission(codec: MissionCodec, data: bytes) -> None:
    """Refuse a mission document that is invalid, not canonical, or not safe to publish."""
    try:
        doc = codec.parse_mission_document(data, check_public_safe=True)
        canonical = codec.canonical_mission_bytes(doc)
    except PublicLeakError as exc:
        # Holds only rule names and field paths.
        raise StaticExportLeakError(f"mission document refused: {exc}") from None
    except Exception as exc:
        # A parser error can hold the input, so it is neither repeated nor chained.
        raise StaticExportError(f"mission document refused: {type(exc).__name__}") from None
    if canonical != data:
        raise StaticExportError("mission document refused: not canonical JSON")


def _read_mission(codec: MissionCodec, path: Path) -> bytes:
    try:
        with open_directory(path.parent) as directory:
            data = read_at(directory, (path.name,), MAX_MISSION_BYTES)
    except (OSError, ValueError) as exc:
        raise StaticExportError(f"mission document unreadable: {type(exc).__name__}") from None
    _check_mission(codec, data)
    return data


def export_static_frontier(
    ledger_dir: Path,
    output_dir: Path,
    *,
    title: str = "SwarmLab Frontier",
    problem_ids: Sequence[str] | None = None,
    require_security_acceptance: bool = False,
    loss_curve_dir: Path | None = None,
    loss_curve_codec: LossCurveCodec | None = None,
    trusted_pubkeys: TrustedPubkeys | None = None,
    mission_path: Path | None = None,
    mission_codec: MissionCodec | None = None,
    public_loss_curve: bool = False,
) -> StaticExportResult:
    """Verify the ledger, render the explorer, leak-scan it, and install it into ``output_dir``.

    Nothing is written unless every check passes. ``output_dir`` is replaced
    as a whole, so stale files from an earlier export never survive. It must be
    absent, empty, or a clean earlier export, and must not overlap an input directory.
    ``loss_curve_dir`` adds the verified loss-curve view and needs ``loss_curve_codec``.
    ``trusted_pubkeys`` pins the Witness keys. Without it the page warns about E3 and E4 receipts.
    ``mission_path`` adds a canonical mission document and needs ``mission_codec``.
    ``public_loss_curve`` builds the loss-curve view again with an empty decision inbox. It is
    implied by a mission document.
    """
    out = Path(output_dir)
    if (loss_curve_dir is None) != (loss_curve_codec is None):
        raise StaticExportError("loss_curve_dir and loss_curve_codec go together")
    if (mission_path is None) != (mission_codec is None):
        raise StaticExportError("mission_path and mission_codec go together")
    if public_loss_curve and loss_curve_dir is None:
        raise StaticExportError("public_loss_curve needs loss_curve_dir")
    _check_no_overlap(Path(ledger_dir), out)
    if loss_curve_dir is not None:
        _check_no_overlap(loss_curve_dir, out, "loss-curve")
    if mission_path is not None:
        _check_no_overlap(mission_path, out, "mission")
    _check_replaceable(out)
    mission = None
    if mission_path is not None and mission_codec is not None:
        mission = _read_mission(mission_codec, mission_path)
    loss_curve = None
    if loss_curve_dir is not None and loss_curve_codec is not None:
        try:
            read = read_public_view if public_loss_curve or mission is not None else read_view
            loss_curve = read(loss_curve_codec, loss_curve_dir)
        except PublicLeakError as exc:
            raise StaticExportLeakError(f"loss-curve view refused: {exc}") from None
        except LossCurveError as exc:
            raise StaticExportError(f"loss-curve view refused: {exc}") from None
    payload = build_frontier_payload(
        ledger_dir,
        title=title,
        problem_ids=problem_ids,
        require_security_acceptance=require_security_acceptance,
        trusted_pubkeys=trusted_pubkeys,
    )
    files = _render_bundle(payload, loss_curve, mission)
    _scan_bundle(payload, files, public=public_loss_curve or mission is not None)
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


def verify_static_bundle(
    output_dir: Path,
    *,
    loss_curve_codec: LossCurveCodec | None = None,
    mission_codec: MissionCodec = mission_control,
) -> list[str]:
    """Re-check a bundle against its manifest; returns problems, never raises on bad input.

    The directory must be a real directory (not a symlink) holding exactly the
    exporter file set plus ``manifest.json``, with no symlinks anywhere. The
    manifest must be exporter-owned and list exactly :data:`BUNDLE_FILES`
    (and :data:`MISSION_FILE` or :data:`LOSS_CURVE_FILES` if they are there) before any listed file is opened,
    and only those fixed paths are read. A loss-curve view is checked against the manifest;
    ``loss_curve_codec`` also recomputes it from its own data. A mission document is always
    validated and leak-checked, and so are the explorer page and data next to it. A loss-curve
    view next to it must have an empty inbox, and cannot be verified without its codec.
    """
    try:
        return _verify_bundle(Path(output_dir), loss_curve_codec, mission_codec)
    except OSError as exc:
        return [f"bundle unreadable ({type(exc).__name__})"]


def _loss_curve_problems(codec: LossCurveCodec, files: Mapping[str, bytes]) -> list[str]:
    try:
        view = verify_view(codec, files[LOSS_CURVE_JSON], files[LOSS_CURVE_PAGE])
    except LossCurveError as exc:
        return [f"{LOSS_CURVE_DIR}: {exc}"]
    if view.inbox_json != files[LOSS_CURVE_INBOX]:
        return [f"{LOSS_CURVE_INBOX}: does not match {LOSS_CURVE_JSON}"]
    return []


def _mission_problems(
    codec: MissionCodec, loss_curve_codec: LossCurveCodec | None, files: Mapping[str, bytes]
) -> list[str]:
    problems: list[str] = []
    try:
        _check_mission(codec, files[MISSION_FILE])
    except StaticExportError as exc:
        problems.append(f"{MISSION_FILE}: {exc}")
    try:
        _check_public_page(loads_strict(files[DATA_FILE]), files["index.html"])
    except StaticExportError as exc:
        problems.append(str(exc))
    except (ValueError, RecursionError):
        problems.append(f"{DATA_FILE}: not strict JSON")
    if LOSS_CURVE_JSON in files:
        if loss_curve_codec is None:
            problems.append(f"{LOSS_CURVE_DIR}: cannot be verified without a loss_curve_codec")
        try:
            check_public_files(
                files[LOSS_CURVE_JSON],
                files[LOSS_CURVE_PAGE],
                files[LOSS_CURVE_INBOX],
                codec=loss_curve_codec,
            )
        except (LossCurveError, PublicLeakError) as exc:
            problems.append(f"{LOSS_CURVE_DIR}: {exc}")
    return problems


def _verify_bundle(
    root: Path, codec: LossCurveCodec | None, mission_codec: MissionCodec
) -> list[str]:
    try:
        mode = root.lstat().st_mode
    except FileNotFoundError:
        return ["bundle directory does not exist"]
    except OSError as exc:
        return [f"bundle directory unreadable ({type(exc).__name__})"]
    if stat.S_ISLNK(mode):
        return ["bundle directory is a symlink"]
    if not stat.S_ISDIR(mode):
        return ["bundle path is not a directory"]
    try:
        layout = _layout_problems(root)
    except OSError as exc:
        return [f"bundle directory unreadable ({type(exc).__name__})"]
    if layout:
        return layout
    manifest, problems = _load_manifest(root)
    if manifest is None:
        return problems
    listed = cast(dict[str, dict[str, object]], manifest["files"])
    contents: dict[str, bytes] = {}
    with open_directory(root) as directory:
        for rel in listed:
            try:
                data = read_at(directory, Path(rel).parts, MAX_BUNDLE_FILE_BYTES)
            except FileNotFoundError:
                problems.append(f"{rel}: missing")
                continue
            except OSError as exc:
                if exc.errno == errno.ELOOP:
                    problems.append(f"{rel}: symlink inside bundle")
                elif exc.errno in (errno.EISDIR, errno.EINVAL):
                    problems.append(f"{rel}: not a regular file")
                else:
                    problems.append(f"{rel}: unreadable ({type(exc).__name__})")
                continue
            contents[rel] = data
            entry = listed[rel]
            if entry.get("bytes") != len(data):
                problems.append(f"{rel}: size mismatch")
            if entry.get("sha256") != hashlib.sha256(data).hexdigest():
                problems.append(f"{rel}: sha256 mismatch")
    if not problems:
        problems.extend(_consistency_problems(contents))
        if codec is not None and LOSS_CURVE_JSON in contents:
            problems.extend(_loss_curve_problems(codec, contents))
        if MISSION_FILE in contents:
            problems.extend(_mission_problems(mission_codec, codec, contents))
    return problems
