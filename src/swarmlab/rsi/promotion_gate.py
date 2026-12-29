"""Deterministic fail-closed model promotion gate over SwarmLab bakeoff reports.

Consumes offline scoring reports emitted by ``swarmlab.rsi.bakeoff.report(...)``
plus optional holdout pack reports, renders an immutable ``PromotionDecision``,
and optionally applies an atomic, rollback-backed router promotion to an OSS
backends config (e.g. ``oss_backends.json``).

Fail-closed invariants:

- Missing baseline or candidate arm in primary or any holdout report -> ``REJECT``.
- Missing, malformed, or incomplete ``policies`` / ``pools`` pack membership,
  mismatched baseline/candidate seed grids, uneven per-pack seed grids, or
  inconsistent summary statistics -> ``REJECT``.
- Any non-finite or overflowing numeric metric (``NaN``, ``Inf``, ``-Inf``) or
  malformed report structure -> ``REJECT``.
- Candidate error rate exceeding ``max_candidate_error_rate`` -> ``REJECT``.
- Fewer than 8 paired seed observations (``MIN_PAIRED_OBSERVATIONS``, matching
  ``bakeoff.paired_test``'s native significance floor) or
  ``nonzero_pairs < min_nonzero_pairs`` on the primary report ->
  ``INSUFFICIENT_DATA``.
- One-sided paired randomization ``p_value > alpha`` or ``mean_delta <= 0`` or
  ``mean_delta < min_relative_gain`` or ``significant is False`` -> ``REJECT``.
- Missing holdout reports when ``require_holdout=True``, missing per-pack
  evidence on any holdout report, or ANY individual holdout pack regressing
  beyond ``max_holdout_regression_ratio`` -> ``REJECT``.
  ``max_holdout_regression_ratio`` is the maximum tolerated absolute drop in
  relative-improvement score
  (``candidate_relative_improvement - baseline_relative_improvement``) on any
  individual holdout pack (e.g. ``0.03`` allows a pack ``mean_delta >= -0.03``,
  while ``0.0`` forbids any negative pack ``mean_delta``).
- ``apply_router_promotion`` refuses to mutate unless
  ``decision.verdict == "PROMOTE"``, enforces an explicit arm-to-backend binding
  between ``decision.candidate_arm`` and ``candidate_backend_id``, validates the
  target backend schema against ``swarm_router_v2.py``'s contract (``base_url``,
  ``upstream_model``, positive ``inflight``, optional ``rates``/``timeout_s``/
  ``cooldown_s``), canonicalizes the promoted target to ``oss:<name>``, rejects
  malformed existing tier entries (bare backend names or unknown ``oss:*``
  references), refuses symlinks and FIFOs (``O_NOFOLLOW | O_NONBLOCK``),
  parses strict JSON (no duplicate keys or non-finite constants), writes and
  fsyncs a durable rollback backup snapshot (file AND parent directory) before
  atomically updating ``tiers[tier_name]`` with the canonical ``oss:<name>``
  target at index 0 while preserving deduplicated existing entries as fallbacks.

CLI exit codes:

- ``0``: ``PROMOTE`` (and router update succeeded if ``--apply-on-promote``)
- ``1``: ``REJECT``
- ``3``: ``INSUFFICIENT_DATA``
- ``2``: invalid arguments, unreadable/malformed files, or policy error
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import stat
import sys
import tempfile
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean
from typing import Final, Literal, cast
from urllib.parse import urlparse

from swarmlab.core.srps_harness_rsi import (
    check_recomputed_summary,
    decide_promotion_gate,
    validate_router_promotion_admission,
)
from swarmlab.rsi.bakeoff import paired_test

__all__ = [
    "DEFAULT_MAX_REPORT_BYTES",
    "MIN_PAIRED_OBSERVATIONS",
    "PROMOTION_SCHEMA_VERSION",
    "PackSummary",
    "PromotionDecision",
    "PromotionPolicy",
    "PromotionVerdict",
    "RouterPromotionResult",
    "apply_router_promotion",
    "build_parser",
    "evaluate_promotion",
    "load_strict_json_file",
    "main",
]

PROMOTION_SCHEMA_VERSION: Final[int] = 1
DEFAULT_MAX_REPORT_BYTES: Final[int] = 64 * 1024 * 1024
MIN_PAIRED_OBSERVATIONS: Final[int] = 8
_OSS_BACKEND_NAME_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9._-]{1,64}$")

type PromotionVerdict = Literal["PROMOTE", "REJECT", "INSUFFICIENT_DATA"]
type ReportSource = Literal["primary", "holdout"]


def _is_finite_number(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _as_dict(value: object) -> dict[str, object] | None:
    if isinstance(value, dict):
        return cast(dict[str, object], value)
    return None


def _as_list(value: object) -> list[object] | None:
    if isinstance(value, list):
        return cast(list[object], value)
    return None


def _reject_non_finite_constant(token: str) -> object:
    raise ValueError(f"non-finite JSON constant rejected: {token!r}")


def _strict_object_pairs_hook(pairs: list[tuple[str, object]]) -> dict[str, object]:
    out: dict[str, object] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"duplicate JSON key rejected: {key!r}")
        out[key] = value
    return out


def _loads_strict_json(raw: str) -> object:
    try:
        return json.loads(
            raw,
            parse_constant=_reject_non_finite_constant,
            object_pairs_hook=_strict_object_pairs_hook,
        )
    except RecursionError as exc:
        raise ValueError("JSON nesting depth exceeded") from exc


def _refuse_symlinks_in_path(path: Path) -> None:
    for part in (*reversed(path.parents), path):
        if part.is_symlink():
            raise ValueError(f"refusing symlink path component: {part}")


def _paths_collide(left: Path, right: Path) -> bool:
    if left.resolve(strict=False) == right.resolve(strict=False):
        return True
    if left.exists() and right.exists():
        try:
            return os.path.samefile(left, right)
        except OSError:
            return False
    return False


def _read_bytes_nofollow(path: Path, *, max_bytes: int = DEFAULT_MAX_REPORT_BYTES) -> bytes:
    _refuse_symlinks_in_path(path)
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        raise ValueError(f"unable to open file {path}: {exc}") from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"path is not a regular file: {path}")
        if st.st_size > max_bytes:
            raise ValueError(
                f"file exceeds maximum allowed size ({st.st_size} > {max_bytes} bytes): {path}"
            )
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = os.read(fd, 65_536)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise ValueError(f"file exceeds maximum read size ({max_bytes} bytes): {path}")
            chunks.append(chunk)
        return b"".join(chunks)
    finally:
        os.close(fd)


def load_strict_json_file(
    path: Path | str,
    *,
    max_bytes: int = DEFAULT_MAX_REPORT_BYTES,
) -> tuple[dict[str, object], str, bytes]:
    """Read a JSON object file refusing symlinks, duplicate keys, and non-finite constants.

    Returns ``(parsed_dict, sha256_hex, raw_bytes)``.
    """
    file_path = Path(path)
    raw_bytes = _read_bytes_nofollow(file_path, max_bytes=max_bytes)
    digest = hashlib.sha256(raw_bytes).hexdigest()
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"invalid UTF-8 in JSON file {file_path}: {exc}") from exc
    parsed = _loads_strict_json(text)
    obj = _as_dict(parsed)
    if obj is None:
        raise ValueError(f"expected JSON object at root of {file_path}")
    return _FileReport(obj, raw_bytes), digest, raw_bytes


def _atomic_write_bytes(
    target: Path,
    data: bytes,
    *,
    require_dir_fsync: bool = False,
) -> str:
    _refuse_symlinks_in_path(target)
    if target.exists() and target.is_dir():
        raise ValueError(f"output path is a directory: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    _refuse_symlinks_in_path(target.parent)

    with tempfile.NamedTemporaryFile(
        mode="wb",
        dir=target.parent,
        prefix=f".{target.name}.",
        suffix=".tmp",
        delete=False,
    ) as handle:
        tmp_path = Path(handle.name)
        try:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise

    try:
        if target.is_symlink():
            raise ValueError(f"refusing to replace symlink output path: {target}")
        os.replace(tmp_path, target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise

    dir_flags = (
        os.O_RDONLY
        | getattr(os, "O_DIRECTORY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
    )
    try:
        dir_fd = os.open(target.parent, dir_flags)
    except OSError:
        if require_dir_fsync:
            raise
        return hashlib.sha256(data).hexdigest()
    try:
        os.fsync(dir_fd)
    except OSError:
        if require_dir_fsync:
            raise
    finally:
        os.close(dir_fd)
    return hashlib.sha256(data).hexdigest()


class _FileReport(dict[str, object]):
    """Retain the original serialization for checking a file SHA after parsing."""

    def __init__(self, obj: dict[str, object], raw: bytes) -> None:
        super().__init__(obj)
        self.raw = raw


def _matches_pin(report: Mapping[str, object], pin: str) -> bool:
    content = _report_digest(report)
    if not isinstance(report, _FileReport):
        return pin == content
    original = _as_dict(_loads_strict_json(report.raw.decode()))
    return (
        original is not None
        and content == _report_digest(original)
        and pin == hashlib.sha256(report.raw).hexdigest()
    )


def _report_digest(report: Mapping[str, object]) -> str:
    try:
        canonical = json.dumps(report, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError, OverflowError, RecursionError):
        canonical = json.dumps(
            report, sort_keys=True, separators=(",", ":"), allow_nan=True, default=str
        )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _contains_non_finite(value: object) -> bool:
    stack: list[object] = [value]
    while stack:
        current = stack.pop()
        if isinstance(current, bool) or current is None or isinstance(current, str):
            continue
        if isinstance(current, float):
            if not math.isfinite(current):
                return True
            continue
        if isinstance(current, int):
            try:
                if not math.isfinite(current):
                    return True
            except OverflowError:
                return True
            continue
        if isinstance(current, Mapping):
            mapping = cast(Mapping[object, object], current)
            stack.extend(mapping.values())
            continue
        if isinstance(current, (list, tuple)):
            seq = cast(Sequence[object], current)
            stack.extend(seq)
            continue
    return False


@dataclass(frozen=True)
class PromotionPolicy:
    """Strict policy governing automated bakeoff model promotion.

    Attributes:
        baseline_arm: Control arm name in bakeoff reports.
        candidate_arm: Candidate arm name evaluated against ``baseline_arm``.
        alpha: One-sided paired randomization p-value threshold in ``(0, 1)``.
        min_nonzero_pairs: Minimum nonzero paired seed differences required on
            the primary report (enforced alongside ``MIN_PAIRED_OBSERVATIONS``).
        min_relative_gain: Minimum mean paired delta
            (``candidate_relative_improvement - baseline_relative_improvement``)
            required on the primary report.
        max_holdout_regression_ratio: Maximum tolerated absolute drop in
            relative-improvement score
            (``candidate_relative_improvement - baseline_relative_improvement``)
            on any individual holdout pack. For example, ``0.03`` allows any
            holdout pack with ``mean_delta >= -0.03``, while ``0.0`` rejects any
            negative holdout pack ``mean_delta``.
        require_holdout: When ``True``, fail closed (``REJECT``) if no holdout
            reports are supplied.
        max_candidate_error_rate: Maximum tolerated candidate pool/infra error
            rate in ``[0.0, 1.0]``.
    """

    baseline_arm: str
    candidate_arm: str
    alpha: float = 0.05
    min_nonzero_pairs: int = 5
    min_relative_gain: float = 0.0
    max_holdout_regression_ratio: float = 0.0
    require_holdout: bool = False
    max_candidate_error_rate: float = 0.05

    def __post_init__(self) -> None:
        base_obj = cast(object, self.baseline_arm)
        cand_obj = cast(object, self.candidate_arm)
        if not isinstance(base_obj, str) or not base_obj.strip():
            raise ValueError("baseline_arm must be a non-empty string")
        if not isinstance(cand_obj, str) or not cand_obj.strip():
            raise ValueError("candidate_arm must be a non-empty string")
        if self.baseline_arm == self.candidate_arm:
            raise ValueError("baseline_arm and candidate_arm must be distinct")
        if not _is_finite_number(self.alpha) or not (0.0 < self.alpha < 1.0):
            raise ValueError(f"alpha must be finite and in (0, 1), got {self.alpha!r}")
        if type(self.min_nonzero_pairs) is not int or self.min_nonzero_pairs < 1:
            raise ValueError("min_nonzero_pairs must be an integer >= 1")
        if not _is_finite_number(self.min_relative_gain) or self.min_relative_gain < 0.0:
            raise ValueError("min_relative_gain must be finite and >= 0.0")
        if (
            not _is_finite_number(self.max_holdout_regression_ratio)
            or self.max_holdout_regression_ratio < 0.0
        ):
            raise ValueError("max_holdout_regression_ratio must be finite and >= 0.0")
        if type(self.require_holdout) is not bool:
            raise ValueError("require_holdout must be a bool")
        if not _is_finite_number(self.max_candidate_error_rate) or not (
            0.0 <= self.max_candidate_error_rate <= 1.0
        ):
            raise ValueError("max_candidate_error_rate must be finite and in [0.0, 1.0]")

    def to_dict(self) -> dict[str, object]:
        return {
            "baseline_arm": self.baseline_arm,
            "candidate_arm": self.candidate_arm,
            "alpha": self.alpha,
            "min_nonzero_pairs": self.min_nonzero_pairs,
            "min_relative_gain": self.min_relative_gain,
            "max_holdout_regression_ratio": self.max_holdout_regression_ratio,
            "require_holdout": self.require_holdout,
            "max_candidate_error_rate": self.max_candidate_error_rate,
        }


@dataclass(frozen=True)
class PackSummary:
    """Per-pack paired comparison metrics for a primary or holdout report."""

    pack: str
    source: ReportSource
    report_index: int
    total_pairs: int
    valid_pairs: int
    failed_pairs: int
    nonzero_pairs: int
    baseline_mean: float | None
    candidate_mean: float | None
    mean_delta: float | None
    p_value: float | None
    regressed: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "pack": self.pack,
            "source": self.source,
            "report_index": self.report_index,
            "total_pairs": self.total_pairs,
            "valid_pairs": self.valid_pairs,
            "failed_pairs": self.failed_pairs,
            "nonzero_pairs": self.nonzero_pairs,
            "baseline_mean": self.baseline_mean,
            "candidate_mean": self.candidate_mean,
            "mean_delta": self.mean_delta,
            "p_value": self.p_value,
            "regressed": self.regressed,
        }


@dataclass(frozen=True)
class PromotionDecision:
    """Immutable decision produced by ``evaluate_promotion``."""

    verdict: PromotionVerdict
    baseline_arm: str
    candidate_arm: str
    mean_delta: float | None
    p_value: float | None
    nonzero_pairs: int
    total_pairs: int
    candidate_error_rate: float | None
    reasons: tuple[str, ...]
    pack_summaries: tuple[PackSummary, ...]
    primary_report_sha256: str
    holdout_report_sha256s: tuple[str, ...]
    policy: dict[str, object]
    schema_version: int = PROMOTION_SCHEMA_VERSION

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "verdict": self.verdict,
            "baseline_arm": self.baseline_arm,
            "candidate_arm": self.candidate_arm,
            "mean_delta": self.mean_delta,
            "p_value": self.p_value,
            "nonzero_pairs": self.nonzero_pairs,
            "total_pairs": self.total_pairs,
            "candidate_error_rate": self.candidate_error_rate,
            "reasons": list(self.reasons),
            "pack_summaries": [summary.to_dict() for summary in self.pack_summaries],
            "primary_report_sha256": self.primary_report_sha256,
            "holdout_report_sha256s": list(self.holdout_report_sha256s),
            "policy": dict(self.policy),
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True, allow_nan=False) + "\n"


@dataclass(frozen=True)
class RouterPromotionResult:
    """Audit record returned after atomically updating a router config file."""

    router_config_path: str
    backup_path: str
    tier_name: str
    candidate_arm: str
    candidate_backend_id: str
    previous_tier: tuple[str, ...]
    updated_tier: tuple[str, ...]
    previous_sha256: str
    updated_sha256: str
    schema_version: int = PROMOTION_SCHEMA_VERSION

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "router_config_path": self.router_config_path,
            "backup_path": self.backup_path,
            "tier_name": self.tier_name,
            "candidate_arm": self.candidate_arm,
            "candidate_backend_id": self.candidate_backend_id,
            "previous_tier": list(self.previous_tier),
            "updated_tier": list(self.updated_tier),
            "previous_sha256": self.previous_sha256,
            "updated_sha256": self.updated_sha256,
        }


@dataclass(frozen=True)
class _ReportAnalysis:
    error_reason: str | None
    insufficient_reason: str | None
    mean_delta: float | None
    p_value: float | None
    nonzero_pairs: int
    total_pairs: int
    significant: bool
    candidate_error_rate: float | None
    pack_summaries: tuple[PackSummary, ...]


def _extract_expected_packs(
    report: Mapping[str, object],
    *,
    source: ReportSource,
    report_index: int,
) -> tuple[frozenset[str] | None, str | None]:
    """Validate and extract unique expected pack names from ``report['policies']``."""
    raw_policies = report.get("policies")
    policies_list = _as_list(raw_policies)
    if policies_list is None or not policies_list:
        return None, f"{source}[{report_index}]: report missing non-empty 'policies' pack list"
    expected: set[str] = set()
    for item in policies_list:
        entry = _as_dict(item)
        if entry is None:
            return None, f"{source}[{report_index}]: policy entry must be a JSON object"
        name = entry.get("name")
        if not isinstance(name, str) or not name.strip():
            return None, f"{source}[{report_index}]: policy entry missing non-empty 'name'"
        if name in expected:
            return None, f"{source}[{report_index}]: duplicate pack {name!r} in 'policies'"
        expected.add(name)
    return frozenset(expected), None


def _extract_explicit_error_rate(arm_row: Mapping[str, object]) -> tuple[float | None, str | None]:
    """Return ``(rate, error_reason)`` for optional explicit error metrics on an arm summary."""
    rates: list[float] = []
    if "error_rate" in arm_row and arm_row["error_rate"] is not None:
        raw = arm_row["error_rate"]
        if not _is_finite_number(raw):
            return None, "non-finite candidate error_rate"
        rate = float(cast(int | float, raw))
        if not (0.0 <= rate <= 1.0):
            return None, f"out-of-range candidate error_rate: {rate}"
        rates.append(rate)
    if "errors" in arm_row and arm_row["errors"] is not None:
        raw_errors = arm_row["errors"]
        if type(raw_errors) is not int or raw_errors < 0:
            return None, "invalid candidate errors count"
        raw_episodes = arm_row.get("episodes")
        if type(raw_episodes) is int and raw_episodes > 0:
            rates.append(min(1.0, raw_errors / raw_episodes))
        elif raw_errors > 0:
            rates.append(1.0)
    return (max(rates) if rates else None), None


def _verify_comparison_matches_recomputed(
    *,
    comparison: Mapping[str, object],
    by_pack_deltas: Mapping[str, Sequence[float]],
    mean_delta: float,
    nonzero_pairs: int,
    p_value: float,
    source: ReportSource,
    report_index: int,
) -> str | None:
    """Verify embedded summary fields in ``comparisons[candidate_arm]`` match recomputed values."""
    reported_mean: float | None = None
    if "mean_delta" in comparison:
        raw_m = comparison["mean_delta"]
        if not _is_finite_number(raw_m):
            return f"{source}[{report_index}]: comparison summary has non-finite mean_delta"
        reported_mean = float(cast(int | float, raw_m))
    reported_nonzero: int | None = None
    if "nonzero" in comparison:
        raw_nz = comparison["nonzero"]
        if type(raw_nz) is not int:
            return (
                f"{source}[{report_index}]: comparison nonzero ({raw_nz!r}) "
                f"inconsistent with recomputed nonzero ({nonzero_pairs})"
            )
        reported_nonzero = raw_nz
    reported_p: float | None = None
    if "p_value" in comparison:
        raw_p = comparison["p_value"]
        if not _is_finite_number(raw_p):
            return f"{source}[{report_index}]: comparison summary has non-finite p_value"
        reported_p = float(cast(int | float, raw_p))
    if "pack_deltas" in comparison:
        raw_pd = _as_dict(comparison["pack_deltas"])
        if raw_pd is None:
            return f"{source}[{report_index}]: malformed comparison pack_deltas"
        if set(raw_pd.keys()) != set(by_pack_deltas.keys()):
            return f"{source}[{report_index}]: comparison pack_deltas keys mismatch expected packs"
        for pack, expected_ds in by_pack_deltas.items():
            raw_list = _as_list(raw_pd[pack])
            if raw_list is None or len(raw_list) != len(expected_ds):
                return (
                    f"{source}[{report_index}]: comparison pack_deltas length mismatch on {pack!r}"
                )
            for got, exp in zip(raw_list, expected_ds, strict=True):
                if not _is_finite_number(got):
                    return (
                        f"{source}[{report_index}]: non-finite comparison pack_deltas on {pack!r}"
                    )
                if got != exp:
                    return f"{source}[{report_index}]: comparison pack_deltas mismatch on {pack!r}"
    summary_err = check_recomputed_summary(
        reported_mean_delta=reported_mean,
        recomputed_mean_delta=mean_delta,
        reported_nonzero=reported_nonzero,
        recomputed_nonzero=nonzero_pairs,
        reported_p_value=reported_p,
        recomputed_p_value=p_value,
    )
    if summary_err is not None:
        return f"{source}[{report_index}]: {summary_err}"
    return None


def _analyze_report_from_pools(
    *,
    pools_list: Sequence[object],
    expected_packs: frozenset[str],
    policy: PromotionPolicy,
    source: ReportSource,
    report_index: int,
    baseline_arm_row: Mapping[str, object],
    candidate_arm_row: Mapping[str, object],
    embedded_comparison: Mapping[str, object] | None,
) -> _ReportAnalysis:
    indexed: dict[tuple[str, str, int], dict[str, object]] = {}
    base_pack_seeds: dict[str, set[int]] = defaultdict(set)
    cand_pack_seeds: dict[str, set[int]] = defaultdict(set)
    base_failed_pools = 0
    cand_total_pools = 0
    cand_failed_pools = 0

    for item in pools_list:
        row = _as_dict(item)
        if row is None:
            return _ReportAnalysis(
                f"{source}[{report_index}]: pool entry must be an object",
                None,
                None,
                None,
                0,
                0,
                False,
                None,
                (),
            )
        arm = row.get("arm")
        pack = row.get("pack")
        seed = row.get("seed")
        valid = row.get("valid")
        if (
            not isinstance(arm, str)
            or not isinstance(pack, str)
            or type(seed) is not int
            or type(valid) is not bool
        ):
            return _ReportAnalysis(
                f"{source}[{report_index}]: malformed pool entry fields",
                None,
                None,
                None,
                0,
                0,
                False,
                None,
                (),
            )
        if arm not in (policy.baseline_arm, policy.candidate_arm):
            continue
        if pack not in expected_packs:
            return _ReportAnalysis(
                f"{source}[{report_index}]: unexpected pack {pack!r} not declared in 'policies'",
                None,
                None,
                None,
                0,
                0,
                False,
                None,
                (),
            )
        key = (arm, pack, seed)
        if key in indexed:
            return _ReportAnalysis(
                f"{source}[{report_index}]: duplicate pool entry for {key}",
                None,
                None,
                None,
                0,
                0,
                False,
                None,
                (),
            )
        if valid:
            rel = row.get("relative_improvement")
            if not _is_finite_number(rel):
                return _ReportAnalysis(
                    f"{source}[{report_index}]: non-finite relative_improvement on valid pool {key}",
                    None,
                    None,
                    None,
                    0,
                    0,
                    False,
                    None,
                    (),
                )
        indexed[key] = row
        if arm == policy.baseline_arm:
            base_pack_seeds[pack].add(seed)
            if not valid:
                base_failed_pools += 1
        else:
            cand_pack_seeds[pack].add(seed)
            cand_total_pools += 1
            if not valid:
                cand_failed_pools += 1

    # Require exact expected pack membership across both baseline and candidate arms.
    missing_base = sorted(expected_packs - set(base_pack_seeds))
    missing_cand = sorted(expected_packs - set(cand_pack_seeds))
    if missing_base or missing_cand:
        return _ReportAnalysis(
            f"{source}[{report_index}]: incomplete pack membership "
            f"(missing baseline={missing_base}, missing candidate={missing_cand})",
            None,
            None,
            None,
            0,
            0,
            False,
            None,
            (),
        )

    # Require exact paired seed grids within every pack and across all packs.
    shared_seeds: frozenset[int] | None = None
    for pack in sorted(expected_packs):
        b_seeds = base_pack_seeds[pack]
        c_seeds = cand_pack_seeds[pack]
        if not b_seeds or b_seeds != c_seeds:
            return _ReportAnalysis(
                f"{source}[{report_index}]: mismatched paired seed grid on pack {pack!r} "
                f"(baseline={sorted(b_seeds)}, candidate={sorted(c_seeds)})",
                None,
                None,
                None,
                0,
                0,
                False,
                None,
                (),
            )
        frozen_seeds = frozenset(b_seeds)
        if shared_seeds is None:
            shared_seeds = frozen_seeds
        elif frozen_seeds != shared_seeds:
            return _ReportAnalysis(
                f"{source}[{report_index}]: uneven seed grid across packs "
                f"(pack {pack!r} has {sorted(frozen_seeds)}, expected {sorted(shared_seeds)})",
                None,
                None,
                None,
                0,
                0,
                False,
                None,
                (),
            )

    assert shared_seeds is not None and len(shared_seeds) > 0
    ordered_seeds = sorted(shared_seeds)

    explicit_rate, rate_err = _extract_explicit_error_rate(candidate_arm_row)
    if rate_err is not None:
        return _ReportAnalysis(
            f"{source}[{report_index}]: {rate_err}", None, None, None, 0, 0, False, None, ()
        )

    for arm_label, arm_row, actual_failed in (
        (policy.baseline_arm, baseline_arm_row, base_failed_pools),
        (policy.candidate_arm, candidate_arm_row, cand_failed_pools),
    ):
        if "failed_pools" in arm_row and arm_row["failed_pools"] is not None:
            rep_failed = arm_row["failed_pools"]
            if type(rep_failed) is not int or rep_failed < 0:
                return _ReportAnalysis(
                    f"{source}[{report_index}]: invalid failed_pools on arm {arm_label!r}",
                    None,
                    None,
                    None,
                    0,
                    0,
                    False,
                    None,
                    (),
                )
            if rep_failed != actual_failed:
                return _ReportAnalysis(
                    f"{source}[{report_index}]: arm {arm_label!r} failed_pools ({rep_failed}) "
                    f"inconsistent with pool rows ({actual_failed})",
                    None,
                    None,
                    None,
                    0,
                    0,
                    False,
                    None,
                    (),
                )

    pool_error_rate = cand_failed_pools / cand_total_pools if cand_total_pools > 0 else 1.0
    candidate_error_rate = (
        max(pool_error_rate, explicit_rate) if explicit_rate is not None else pool_error_rate
    )

    by_pack_deltas: dict[str, list[float]] = {}
    pack_summaries: list[PackSummary] = []
    seed_to_deltas: dict[int, list[float]] = defaultdict(list)

    for pack in sorted(expected_packs):
        deltas: list[float] = []
        base_vals: list[float] = []
        cand_vals: list[float] = []
        valid_pairs = 0
        failed_pairs = 0

        for seed in ordered_seeds:
            cand_row = indexed[(policy.candidate_arm, pack, seed)]
            base_row = indexed[(policy.baseline_arm, pack, seed)]
            if cand_row["valid"] is True and base_row["valid"] is True:
                c_rel = float(cast(int | float, cand_row["relative_improvement"]))
                b_rel = float(cast(int | float, base_row["relative_improvement"]))
                delta = c_rel - b_rel
                if not math.isfinite(delta):
                    return _ReportAnalysis(
                        f"{source}[{report_index}]: non-finite pair delta on pack {pack!r}",
                        None,
                        None,
                        None,
                        0,
                        len(ordered_seeds),
                        False,
                        candidate_error_rate,
                        (),
                    )
                valid_pairs += 1
                base_vals.append(b_rel)
                cand_vals.append(c_rel)
            else:
                failed_pairs += 1
                base_rel_obj = base_row.get("relative_improvement", 0.0)
                base_rel = (
                    float(cast(int | float, base_rel_obj))
                    if _is_finite_number(base_rel_obj)
                    else 0.0
                )
                # Match bakeoff._comparison conservative loss penalty for failed pairs.
                delta = min(-1.0, -abs(base_rel))
            deltas.append(delta)
            seed_to_deltas[seed].append(delta)

        by_pack_deltas[pack] = deltas
        pack_test = paired_test(
            deltas, alpha=policy.alpha, min_nonzero_pairs=policy.min_nonzero_pairs
        )
        p_mean_delta = float(cast(float, pack_test["mean_delta"]))
        p_nonzero = int(cast(int, pack_test["nonzero"]))
        p_val = float(cast(float, pack_test["p_value"]))
        regressed = p_mean_delta < -policy.max_holdout_regression_ratio
        pack_summaries.append(
            PackSummary(
                pack=pack,
                source=source,
                report_index=report_index,
                total_pairs=len(ordered_seeds),
                valid_pairs=valid_pairs,
                failed_pairs=failed_pairs,
                nonzero_pairs=p_nonzero,
                baseline_mean=fmean(base_vals) if base_vals else None,
                candidate_mean=fmean(cand_vals) if cand_vals else None,
                mean_delta=p_mean_delta,
                p_value=p_val,
                regressed=regressed,
            )
        )

    # Aggregate strictly by shared paired seed (matching bakeoff._comparison).
    overall_deltas = [fmean(seed_to_deltas[seed]) for seed in ordered_seeds]
    overall = paired_test(
        overall_deltas, alpha=policy.alpha, min_nonzero_pairs=policy.min_nonzero_pairs
    )
    mean_delta = float(cast(float, overall["mean_delta"]))
    nonzero_pairs = int(cast(int, overall["nonzero"]))
    p_value = float(cast(float, overall["p_value"]))
    significant = bool(overall["significant"])

    if not (math.isfinite(mean_delta) and math.isfinite(p_value)):
        return _ReportAnalysis(
            f"{source}[{report_index}]: non-finite overall statistical test output",
            None,
            None,
            None,
            nonzero_pairs,
            len(overall_deltas),
            False,
            candidate_error_rate,
            tuple(pack_summaries),
        )

    if embedded_comparison is not None:
        mismatch = _verify_comparison_matches_recomputed(
            comparison=embedded_comparison,
            by_pack_deltas=by_pack_deltas,
            mean_delta=mean_delta,
            nonzero_pairs=nonzero_pairs,
            p_value=p_value,
            source=source,
            report_index=report_index,
        )
        if mismatch is not None:
            return _ReportAnalysis(
                mismatch,
                None,
                mean_delta,
                p_value,
                nonzero_pairs,
                len(overall_deltas),
                False,
                candidate_error_rate,
                tuple(pack_summaries),
            )

    return _ReportAnalysis(
        error_reason=None,
        insufficient_reason=None,
        mean_delta=mean_delta,
        p_value=p_value,
        nonzero_pairs=nonzero_pairs,
        total_pairs=len(overall_deltas),
        significant=significant,
        candidate_error_rate=candidate_error_rate,
        pack_summaries=tuple(pack_summaries),
    )


def _analyze_report_from_comparison(
    *,
    comparison: Mapping[str, object],
    expected_packs: frozenset[str],
    policy: PromotionPolicy,
    source: ReportSource,
    report_index: int,
    candidate_arm_row: Mapping[str, object],
) -> _ReportAnalysis:
    raw_mean_delta = comparison.get("mean_delta")
    raw_p_value = comparison.get("p_value")
    raw_nonzero = comparison.get("nonzero")
    if (
        not _is_finite_number(raw_mean_delta)
        or not _is_finite_number(raw_p_value)
        or type(raw_nonzero) is not int
        or raw_nonzero < 0
    ):
        return _ReportAnalysis(
            f"{source}[{report_index}]: malformed or non-finite comparison summary",
            None,
            None,
            None,
            0,
            0,
            False,
            None,
            (),
        )
    reported_mean_delta = float(cast(int | float, raw_mean_delta))
    reported_p_value = float(cast(int | float, raw_p_value))
    if not (0.0 <= reported_p_value <= 1.0):
        return _ReportAnalysis(
            f"{source}[{report_index}]: p_value out of [0, 1]: {reported_p_value}",
            None,
            None,
            None,
            raw_nonzero,
            0,
            False,
            None,
            (),
        )
    if "significant" in comparison and type(comparison["significant"]) is not bool:
        return _ReportAnalysis(
            f"{source}[{report_index}]: comparison 'significant' must be a bool",
            None,
            None,
            None,
            raw_nonzero,
            0,
            False,
            None,
            (),
        )

    # Require complete per-pack deltas matching expected_packs with an even seed grid.
    pack_deltas_obj = _as_dict(comparison.get("pack_deltas"))
    if pack_deltas_obj is None or not pack_deltas_obj:
        return _ReportAnalysis(
            f"{source}[{report_index}]: comparison missing required per-pack 'pack_deltas'",
            None,
            None,
            None,
            raw_nonzero,
            0,
            False,
            None,
            (),
        )
    if frozenset(pack_deltas_obj.keys()) != expected_packs:
        return _ReportAnalysis(
            f"{source}[{report_index}]: comparison pack_deltas keys {sorted(pack_deltas_obj)} "
            f"do not match expected policies {sorted(expected_packs)}",
            None,
            None,
            None,
            raw_nonzero,
            0,
            False,
            None,
            (),
        )

    by_pack_deltas: dict[str, list[float]] = {}
    expected_len: int | None = None
    for pack in sorted(expected_packs):
        raw_ds = _as_list(pack_deltas_obj[pack])
        if raw_ds is None or not raw_ds or not all(_is_finite_number(x) for x in raw_ds):
            return _ReportAnalysis(
                f"{source}[{report_index}]: invalid or non-finite pack_deltas for {pack!r}",
                None,
                None,
                None,
                raw_nonzero,
                0,
                False,
                None,
                (),
            )
        ds = [float(cast(int | float, x)) for x in raw_ds]
        if expected_len is None:
            expected_len = len(ds)
        elif len(ds) != expected_len:
            return _ReportAnalysis(
                f"{source}[{report_index}]: uneven pack_deltas length across packs "
                f"(pack {pack!r} has {len(ds)}, expected {expected_len})",
                None,
                None,
                None,
                raw_nonzero,
                0,
                False,
                None,
                (),
            )
        by_pack_deltas[pack] = ds

    assert expected_len is not None and expected_len > 0

    # Require paired observations in 'pairs' matching the exact (pack, seed) grid.
    pairs_raw = _as_list(comparison.get("pairs"))
    if pairs_raw is None or not pairs_raw:
        return _ReportAnalysis(
            f"{source}[{report_index}]: comparison missing required 'pairs' list",
            None,
            None,
            None,
            raw_nonzero,
            0,
            False,
            None,
            (),
        )
    pair_seeds_by_pack: dict[str, list[int]] = defaultdict(list)
    pair_deltas_by_pack: dict[str, list[float]] = defaultdict(list)
    seen_pair_keys: set[tuple[str, int]] = set()
    for item in pairs_raw:
        entry = _as_dict(item)
        if entry is None:
            return _ReportAnalysis(
                f"{source}[{report_index}]: malformed pair entry in comparison",
                None,
                None,
                None,
                raw_nonzero,
                0,
                False,
                None,
                (),
            )
        p_pack = entry.get("pack")
        p_seed = entry.get("seed")
        p_delta = entry.get("delta")
        if (
            not isinstance(p_pack, str)
            or p_pack not in expected_packs
            or type(p_seed) is not int
            or not _is_finite_number(p_delta)
        ):
            return _ReportAnalysis(
                f"{source}[{report_index}]: invalid pair entry fields in comparison",
                None,
                None,
                None,
                raw_nonzero,
                0,
                False,
                None,
                (),
            )
        pk = (p_pack, p_seed)
        if pk in seen_pair_keys:
            return _ReportAnalysis(
                f"{source}[{report_index}]: duplicate pair entry for {pk}",
                None,
                None,
                None,
                raw_nonzero,
                0,
                False,
                None,
                (),
            )
        seen_pair_keys.add(pk)
        pair_seeds_by_pack[p_pack].append(p_seed)
        pair_deltas_by_pack[p_pack].append(float(cast(int | float, p_delta)))

    if frozenset(pair_seeds_by_pack.keys()) != expected_packs:
        return _ReportAnalysis(
            f"{source}[{report_index}]: comparison pairs missing expected packs",
            None,
            None,
            None,
            raw_nonzero,
            0,
            False,
            None,
            (),
        )
    first_seed_order = pair_seeds_by_pack[sorted(expected_packs)[0]]
    for pack in sorted(expected_packs):
        if pair_seeds_by_pack[pack] != first_seed_order:
            return _ReportAnalysis(
                f"{source}[{report_index}]: comparison pairs seed grid mismatch on pack {pack!r}",
                None,
                None,
                None,
                raw_nonzero,
                0,
                False,
                None,
                (),
            )
        if len(pair_deltas_by_pack[pack]) != len(by_pack_deltas[pack]):
            return _ReportAnalysis(
                f"{source}[{report_index}]: comparison pairs count mismatch on pack {pack!r}",
                None,
                None,
                None,
                raw_nonzero,
                0,
                False,
                None,
                (),
            )
        for pd_val, expected_val in zip(
            pair_deltas_by_pack[pack], by_pack_deltas[pack], strict=True
        ):
            if pd_val != expected_val:
                return _ReportAnalysis(
                    f"{source}[{report_index}]: comparison pair delta inconsistent with pack_deltas on {pack!r}",
                    None,
                    None,
                    None,
                    raw_nonzero,
                    0,
                    False,
                    None,
                    (),
                )

    failed_pairs_by_pack: dict[str, int] = defaultdict(int)
    failed_pair_count = 0
    if "failed_pairs" in comparison and comparison["failed_pairs"] is not None:
        failed_pairs_raw = _as_list(comparison["failed_pairs"])
        if failed_pairs_raw is None:
            return _ReportAnalysis(
                f"{source}[{report_index}]: malformed comparison failed_pairs",
                None,
                None,
                None,
                raw_nonzero,
                0,
                False,
                None,
                (),
            )
        failed_pair_count = len(failed_pairs_raw)
        for fp_item in failed_pairs_raw:
            fp_dict = _as_dict(fp_item)
            if fp_dict is None or not isinstance(fp_dict.get("pack"), str):
                return _ReportAnalysis(
                    f"{source}[{report_index}]: malformed failed_pairs entry in comparison",
                    None,
                    None,
                    None,
                    raw_nonzero,
                    0,
                    False,
                    None,
                    (),
                )
            failed_pairs_by_pack[cast(str, fp_dict["pack"])] += 1

    explicit_rate, rate_err = _extract_explicit_error_rate(candidate_arm_row)
    if rate_err is not None:
        return _ReportAnalysis(
            f"{source}[{report_index}]: {rate_err}", None, None, None, 0, 0, False, None, ()
        )
    reported_failed_obj = candidate_arm_row.get("failed_pools", 0)
    if type(reported_failed_obj) is not int or reported_failed_obj < 0:
        return _ReportAnalysis(
            f"{source}[{report_index}]: invalid candidate failed_pools",
            None,
            None,
            None,
            0,
            0,
            False,
            None,
            (),
        )
    total_pack_seed_pairs = len(expected_packs) * expected_len
    pool_error_rate = min(1.0, max(reported_failed_obj, failed_pair_count) / total_pack_seed_pairs)
    candidate_error_rate = (
        max(pool_error_rate, explicit_rate) if explicit_rate is not None else pool_error_rate
    )

    pack_summaries: list[PackSummary] = []
    for pack in sorted(expected_packs):
        ds = by_pack_deltas[pack]
        pt = paired_test(ds, alpha=policy.alpha, min_nonzero_pairs=policy.min_nonzero_pairs)
        pm = float(cast(float, pt["mean_delta"]))
        pn = int(cast(int, pt["nonzero"]))
        pp = float(cast(float, pt["p_value"]))
        p_failed = min(len(ds), failed_pairs_by_pack.get(pack, 0))
        pack_summaries.append(
            PackSummary(
                pack=pack,
                source=source,
                report_index=report_index,
                total_pairs=len(ds),
                valid_pairs=len(ds) - p_failed,
                failed_pairs=p_failed,
                nonzero_pairs=pn,
                baseline_mean=None,
                candidate_mean=None,
                mean_delta=pm,
                p_value=pp,
                regressed=pm < -policy.max_holdout_regression_ratio,
            )
        )

    # Recompute overall paired statistics from the paired per-pack deltas (shared seed unit).
    overall_deltas = [
        fmean(group)
        for group in zip(*(by_pack_deltas[pack] for pack in sorted(expected_packs)), strict=True)
    ]
    overall = paired_test(
        overall_deltas, alpha=policy.alpha, min_nonzero_pairs=policy.min_nonzero_pairs
    )
    mean_delta = float(cast(float, overall["mean_delta"]))
    nonzero_pairs = int(cast(int, overall["nonzero"]))
    p_value = float(cast(float, overall["p_value"]))
    significant = bool(overall["significant"])

    summary_err = check_recomputed_summary(
        reported_mean_delta=reported_mean_delta,
        recomputed_mean_delta=mean_delta,
        reported_nonzero=raw_nonzero,
        recomputed_nonzero=nonzero_pairs,
        reported_p_value=reported_p_value,
        recomputed_p_value=p_value,
    )
    if summary_err is not None:
        return _ReportAnalysis(
            f"{source}[{report_index}]: {summary_err}",
            None,
            mean_delta,
            p_value,
            nonzero_pairs,
            len(overall_deltas),
            False,
            candidate_error_rate,
            tuple(pack_summaries),
        )

    return _ReportAnalysis(
        error_reason=None,
        insufficient_reason=None,
        mean_delta=mean_delta,
        p_value=p_value,
        nonzero_pairs=nonzero_pairs,
        total_pairs=len(overall_deltas),
        significant=significant,
        candidate_error_rate=candidate_error_rate,
        pack_summaries=tuple(pack_summaries),
    )


def _analyze_bakeoff_report(
    report: Mapping[str, object],
    *,
    policy: PromotionPolicy,
    source: ReportSource,
    report_index: int,
) -> _ReportAnalysis:
    if _contains_non_finite(report):
        return _ReportAnalysis(
            f"{source}[{report_index}]: report contains non-finite numeric values",
            None,
            None,
            None,
            0,
            0,
            False,
            None,
            (),
        )

    arms = _as_dict(report.get("arms"))
    if arms is None:
        return _ReportAnalysis(
            f"{source}[{report_index}]: report missing 'arms' mapping",
            None,
            None,
            None,
            0,
            0,
            False,
            None,
            (),
        )

    baseline_row = _as_dict(arms.get(policy.baseline_arm))
    if baseline_row is None:
        return _ReportAnalysis(
            f"{source}[{report_index}]: missing baseline arm {policy.baseline_arm!r}",
            None,
            None,
            None,
            0,
            0,
            False,
            None,
            (),
        )

    candidate_row = _as_dict(arms.get(policy.candidate_arm))
    if candidate_row is None:
        return _ReportAnalysis(
            f"{source}[{report_index}]: missing candidate arm {policy.candidate_arm!r}",
            None,
            None,
            None,
            0,
            0,
            False,
            None,
            (),
        )

    expected_packs, policy_err = _extract_expected_packs(
        report, source=source, report_index=report_index
    )
    if policy_err is not None or expected_packs is None:
        return _ReportAnalysis(
            policy_err or f"{source}[{report_index}]: missing expected policies",
            None,
            None,
            None,
            0,
            0,
            False,
            None,
            (),
        )

    raw_comparisons = report.get("comparisons")
    comparisons: dict[str, object] | None = None
    if raw_comparisons is not None:
        comparisons = _as_dict(raw_comparisons)
        if comparisons is None:
            return _ReportAnalysis(
                f"{source}[{report_index}]: malformed 'comparisons' field (expected object)",
                None,
                None,
                None,
                0,
                0,
                False,
                None,
                (),
            )

    embedded_comparison: dict[str, object] | None = None
    control = report.get("control")
    if (
        control == policy.baseline_arm
        and comparisons is not None
        and policy.candidate_arm in comparisons
    ):
        embedded_comparison = _as_dict(comparisons.get(policy.candidate_arm))
        if embedded_comparison is None:
            return _ReportAnalysis(
                f"{source}[{report_index}]: malformed comparison entry for {policy.candidate_arm!r}",
                None,
                None,
                None,
                0,
                0,
                False,
                None,
                (),
            )

    pools: list[object] | None = None
    if "pools" in report:
        pools = _as_list(report["pools"])
        if pools is None:
            return _ReportAnalysis(
                f"{source}[{report_index}]: malformed 'pools' field (expected list)",
                None,
                None,
                None,
                0,
                0,
                False,
                None,
                (),
            )

    if pools is not None and len(pools) > 0:
        return _analyze_report_from_pools(
            pools_list=pools,
            expected_packs=expected_packs,
            policy=policy,
            source=source,
            report_index=report_index,
            baseline_arm_row=baseline_row,
            candidate_arm_row=candidate_row,
            embedded_comparison=embedded_comparison,
        )

    # Summarized bakeoff reports without per-pool rows must still supply full
    # per-pack paired evidence and match recomputed statistics.
    if embedded_comparison is not None:
        return _analyze_report_from_comparison(
            comparison=embedded_comparison,
            expected_packs=expected_packs,
            policy=policy,
            source=source,
            report_index=report_index,
            candidate_arm_row=candidate_row,
        )

    return _ReportAnalysis(
        f"{source}[{report_index}]: missing paired pool and comparison evidence for "
        f"{policy.baseline_arm!r} vs {policy.candidate_arm!r}",
        None,
        None,
        None,
        0,
        0,
        False,
        None,
        (),
    )


def evaluate_promotion(
    primary_report: Mapping[str, object],
    *,
    policy: PromotionPolicy,
    holdout_reports: Sequence[Mapping[str, object]] = (),
    primary_digest: str | None = None,
    holdout_digests: Sequence[str] | None = None,
) -> PromotionDecision:
    """Evaluate a primary bakeoff report and optional holdout reports against ``policy``."""
    primary_sha = primary_digest or _report_digest(primary_report)
    if holdout_digests is not None:
        if len(holdout_digests) != len(holdout_reports):
            raise ValueError("holdout_digests length must match holdout_reports length")
        resolved_holdout_shas = tuple(holdout_digests)
    else:
        resolved_holdout_shas = tuple(_report_digest(r) for r in holdout_reports)

    primary = _analyze_bakeoff_report(
        primary_report, policy=policy, source="primary", report_index=0
    )

    reject_reasons: list[str] = []
    if primary_digest is not None and not _matches_pin(primary_report, primary_digest):
        reject_reasons.append("primary report digest mismatch")
    if holdout_digests is not None:
        for i, (held, pin) in enumerate(zip(holdout_reports, resolved_holdout_shas, strict=True)):
            if not _matches_pin(held, pin):
                reject_reasons.append(f"holdout[{i}] report digest mismatch")
    insufficient_reasons: list[str] = []
    all_summaries: list[PackSummary] = list(primary.pack_summaries)

    if primary.error_reason is not None:
        reject_reasons.append(primary.error_reason)
    elif primary.insufficient_reason is not None:
        insufficient_reasons.append(primary.insufficient_reason)
    else:
        if (
            primary.candidate_error_rate is not None
            and primary.candidate_error_rate > policy.max_candidate_error_rate
        ):
            reject_reasons.append(
                f"primary candidate error rate {primary.candidate_error_rate:.4f} "
                f"exceeds max_candidate_error_rate {policy.max_candidate_error_rate:.4f}"
            )
        if primary.total_pairs < MIN_PAIRED_OBSERVATIONS:
            insufficient_reasons.append(
                f"primary paired observations ({primary.total_pairs}) < "
                f"native minimum ({MIN_PAIRED_OBSERVATIONS})"
            )
        if primary.nonzero_pairs < policy.min_nonzero_pairs:
            insufficient_reasons.append(
                f"primary nonzero pairs ({primary.nonzero_pairs}) < "
                f"min_nonzero_pairs ({policy.min_nonzero_pairs})"
            )
        if not insufficient_reasons:
            assert primary.mean_delta is not None and primary.p_value is not None
            if primary.mean_delta <= 0.0:
                reject_reasons.append(
                    f"candidate failed to beat baseline (mean_delta={primary.mean_delta:.6f})"
                )
            elif primary.mean_delta < policy.min_relative_gain:
                reject_reasons.append(
                    f"primary mean_delta {primary.mean_delta:.6f} < "
                    f"min_relative_gain {policy.min_relative_gain:.6f}"
                )
            if primary.p_value > policy.alpha:
                reject_reasons.append(
                    f"primary p_value {primary.p_value:.6f} > alpha {policy.alpha:.6f}"
                )
            elif not primary.significant:
                reject_reasons.append(
                    "primary paired_test marked result statistically insignificant"
                )

    if policy.require_holdout and not holdout_reports:
        reject_reasons.append("require_holdout is True but no holdout reports were supplied")

    for idx, holdout in enumerate(holdout_reports):
        h_res = _analyze_bakeoff_report(holdout, policy=policy, source="holdout", report_index=idx)
        all_summaries.extend(h_res.pack_summaries)
        if h_res.error_reason is not None:
            reject_reasons.append(h_res.error_reason)
            continue
        if h_res.insufficient_reason is not None:
            reject_reasons.append(
                f"holdout[{idx}]: missing paired observations to verify non-regression"
            )
            continue
        if (
            h_res.candidate_error_rate is not None
            and h_res.candidate_error_rate > policy.max_candidate_error_rate
        ):
            reject_reasons.append(
                f"holdout[{idx}] candidate error rate {h_res.candidate_error_rate:.4f} "
                f"exceeds max_candidate_error_rate {policy.max_candidate_error_rate:.4f}"
            )
        if not h_res.pack_summaries:
            reject_reasons.append(f"holdout[{idx}]: missing per-pack evidence")
            continue
        for ps in h_res.pack_summaries:
            if ps.valid_pairs == 0:
                reject_reasons.append(f"holdout[{idx}] pack {ps.pack!r} has zero valid pairs")
            elif ps.mean_delta is None or ps.mean_delta < -policy.max_holdout_regression_ratio:
                reject_reasons.append(
                    f"holdout[{idx}] pack {ps.pack!r} regressed "
                    f"(mean_delta={ps.mean_delta!r} < -{policy.max_holdout_regression_ratio:.6f})"
                )

    verdict = cast(
        PromotionVerdict,
        decide_promotion_gate(
            reject_count=len(reject_reasons),
            insufficient_count=len(insufficient_reasons),
        ),
    )
    if verdict == "REJECT":
        reasons = tuple(reject_reasons + insufficient_reasons)
    elif verdict == "INSUFFICIENT_DATA":
        reasons = tuple(insufficient_reasons)
    else:
        reasons = (
            f"candidate {policy.candidate_arm!r} beat {policy.baseline_arm!r} "
            f"(mean_delta={primary.mean_delta:.6f}, p_value={primary.p_value:.6f}, "
            f"nonzero_pairs={primary.nonzero_pairs}, holdout_reports={len(holdout_reports)})",
        )

    return PromotionDecision(
        verdict=verdict,
        baseline_arm=policy.baseline_arm,
        candidate_arm=policy.candidate_arm,
        mean_delta=primary.mean_delta,
        p_value=primary.p_value,
        nonzero_pairs=primary.nonzero_pairs,
        total_pairs=primary.total_pairs,
        candidate_error_rate=primary.candidate_error_rate,
        reasons=reasons,
        pack_summaries=tuple(all_summaries),
        primary_report_sha256=primary_sha,
        holdout_report_sha256s=resolved_holdout_shas,
        policy=policy.to_dict(),
    )


def _validate_arm_backend_binding(
    *,
    verdict: str,
    candidate_arm: str,
    candidate_backend_id: str,
    arm_to_backend: Mapping[str, str] | None,
) -> None:
    """Enforce explicit or exact identity binding between evaluated arm and router backend."""
    if arm_to_backend is not None:
        arm_map_obj = cast(object, arm_to_backend)
        if not isinstance(arm_map_obj, Mapping):
            raise ValueError("arm_to_backend must be a mapping from arm name to backend ID")
        raw_map = cast(Mapping[object, object], arm_map_obj)
        for arm_key, backend_val in raw_map.items():
            if not isinstance(arm_key, str) or not arm_key.strip():
                raise ValueError("arm_to_backend keys must be non-empty strings")
            if not isinstance(backend_val, str) or not backend_val.strip():
                raise ValueError("arm_to_backend values must be non-empty strings")
    err = validate_router_promotion_admission(
        verdict=verdict,
        candidate_arm=candidate_arm,
        candidate_backend_id=candidate_backend_id,
        arm_to_backend=arm_to_backend,
    )
    if err is not None:
        raise ValueError(err)


def _resolve_and_validate_backend(
    backends: Mapping[str, object],
    candidate_backend_id: str,
) -> str:
    """Validate ``candidate_backend_id`` against swarm_router_v2's schema and return canonical ``oss:<name>``."""
    if candidate_backend_id.startswith("oss:"):
        backend_key = candidate_backend_id.removeprefix("oss:")
    else:
        backend_key = candidate_backend_id

    if not backend_key or not _OSS_BACKEND_NAME_RE.match(backend_key):
        raise ValueError(
            f"invalid oss backend name in candidate_backend_id: {candidate_backend_id!r}"
        )
    if backend_key not in backends:
        raise ValueError(
            f"candidate backend {candidate_backend_id!r} not found in router config 'backends'"
        )

    entry = _as_dict(backends[backend_key])
    if entry is None:
        raise ValueError(f"router backend {backend_key!r} config must be a JSON object")

    base_url = entry.get("base_url")
    if not isinstance(base_url, str) or not base_url.strip():
        raise ValueError(f"router backend {backend_key!r} missing valid 'base_url'")
    parsed = urlparse(base_url.strip())
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError(
            f"router backend {backend_key!r} has invalid 'base_url' (expected http/https URL)"
        )
    try:
        _ = parsed.port
    except ValueError as exc:
        raise ValueError(f"router backend {backend_key!r} has invalid port in 'base_url'") from exc

    upstream_model = entry.get("upstream_model")
    if not isinstance(upstream_model, str) or not upstream_model.strip():
        raise ValueError(f"router backend {backend_key!r} missing non-empty 'upstream_model'")

    inflight = entry.get("inflight", 32)
    if type(inflight) is not int or not (1 <= inflight <= 1024):
        raise ValueError(
            f"router backend {backend_key!r} 'inflight' must be an int in [1, 1024], got {inflight!r}"
        )

    if "timeout_s" in entry:
        timeout_s = entry["timeout_s"]
        if not _is_finite_number(timeout_s) or not (
            1.0 <= float(cast(int | float, timeout_s)) <= 600.0
        ):
            raise ValueError(
                f"router backend {backend_key!r} 'timeout_s' must be finite in [1, 600]"
            )

    if "cooldown_s" in entry:
        cooldown_s = entry["cooldown_s"]
        if not _is_finite_number(cooldown_s) or not (
            0.0 <= float(cast(int | float, cooldown_s)) <= 600.0
        ):
            raise ValueError(
                f"router backend {backend_key!r} 'cooldown_s' must be finite in [0, 600]"
            )

    if "rates" in entry and entry["rates"] is not None:
        rates = _as_dict(entry["rates"])
        if rates is None:
            raise ValueError(f"router backend {backend_key!r} 'rates' must be an object")
        for rk in ("in", "out", "cache_read"):
            if rk in rates:
                rv = rates[rk]
                if not _is_finite_number(rv) or float(cast(int | float, rv)) < 0.0:
                    raise ValueError(
                        f"router backend {backend_key!r} rate {rk!r} must be finite and >= 0.0"
                    )

    key_file = entry.get("api_key_file")
    key_env = entry.get("api_key_env")
    if key_file is not None and (not isinstance(key_file, str) or not key_file.strip()):
        raise ValueError(
            f"router backend {backend_key!r} 'api_key_file' must be a non-empty string"
        )
    if key_env is not None and (not isinstance(key_env, str) or not key_env.strip()):
        raise ValueError(f"router backend {backend_key!r} 'api_key_env' must be a non-empty string")
    if key_file and key_env:
        raise ValueError(
            f"router backend {backend_key!r} cannot specify both 'api_key_file' and 'api_key_env'"
        )

    return f"oss:{backend_key}"


def _plan_backup_path(
    config_path: Path,
    *,
    previous_sha: str,
    raw_bytes: bytes,
    backup_dir: Path | str | None,
) -> Path:
    target_backup_dir = Path(backup_dir) if backup_dir is not None else config_path.parent
    _refuse_symlinks_in_path(target_backup_dir)
    if target_backup_dir.exists() and not target_backup_dir.is_dir():
        raise ValueError(f"backup_dir exists and is not a directory: {target_backup_dir}")
    backup_path = target_backup_dir / f"{config_path.name}.bak-{previous_sha[:16]}"
    if backup_path.is_symlink():
        raise ValueError(f"refusing symlink backup path: {backup_path}")
    if backup_path.exists():
        existing_backup = _read_bytes_nofollow(backup_path)
        if existing_backup != raw_bytes:
            backup_path = target_backup_dir / f"{config_path.name}.bak-{previous_sha}"
            if backup_path.is_symlink():
                raise ValueError(f"refusing symlink backup path: {backup_path}")
    if _paths_collide(backup_path, config_path):
        raise ValueError(f"backup path collides with router config path: {backup_path}")
    return backup_path


def apply_router_promotion(
    router_config_path: Path | str,
    *,
    tier_name: str,
    candidate_backend_id: str,
    decision: PromotionDecision,
    backup_dir: Path | str | None = None,
    arm_to_backend: Mapping[str, str] | None = None,
    disjoint_paths: Sequence[Path | str] = (),
) -> RouterPromotionResult:
    """Atomically promote ``candidate_backend_id`` to index 0 of ``tiers[tier_name]``.

    Refuses to mutate unless ``decision.verdict == "PROMOTE"``, enforces explicit
    arm-to-backend binding against ``decision.candidate_arm``, validates strict
    JSON and ``swarm_router_v2.py`` backend schema, refuses symlinks and path
    collisions, and durably writes + fsyncs a rollback backup (file AND parent
    directory) before replacing ``router_config_path``.
    """
    decision_obj = cast(object, decision)
    if not isinstance(decision_obj, PromotionDecision) or decision_obj.verdict != "PROMOTE":
        verdict_repr = (
            decision_obj.verdict
            if isinstance(decision_obj, PromotionDecision)
            else type(decision_obj).__name__
        )
        raise ValueError(
            f"refusing router promotion: decision verdict must be 'PROMOTE', got {verdict_repr!r}"
        )
    tier_obj = cast(object, tier_name)
    cand_obj = cast(object, candidate_backend_id)
    if not isinstance(tier_obj, str) or not tier_obj.startswith("tier:") or len(tier_obj) <= 5:
        raise ValueError(f"tier_name must start with 'tier:' and be non-empty, got {tier_obj!r}")
    if not isinstance(cand_obj, str) or not cand_obj.strip():
        raise ValueError("candidate_backend_id must be a non-empty string")

    _validate_arm_backend_binding(
        verdict=decision.verdict,
        candidate_arm=decision.candidate_arm,
        candidate_backend_id=candidate_backend_id,
        arm_to_backend=arm_to_backend,
    )

    config_path = Path(router_config_path)
    config, previous_sha, raw_bytes = load_strict_json_file(config_path)

    backends = _as_dict(config.get("backends"))
    if backends is None:
        raise ValueError(f"router config {config_path} missing 'backends' object")
    canonical_target = _resolve_and_validate_backend(backends, candidate_backend_id)

    tiers = _as_dict(config.get("tiers"))
    if tiers is None:
        raise ValueError(f"router config {config_path} missing 'tiers' object")
    if tier_name not in tiers:
        raise ValueError(f"tier {tier_name!r} not found in router config 'tiers'")
    raw_tier_entries = _as_list(tiers[tier_name])
    if raw_tier_entries is None or not all(
        isinstance(item, str) and bool(item) and item == item.strip() for item in raw_tier_entries
    ):
        raise ValueError(f"tiers[{tier_name!r}] must be a list of non-empty backend strings")

    previous_tier = tuple(cast(list[str], raw_tier_entries))
    for entry in previous_tier:
        if entry.startswith("oss:"):
            ref_key = entry.removeprefix("oss:")
            if not ref_key or not _OSS_BACKEND_NAME_RE.match(ref_key) or ref_key not in backends:
                raise ValueError(
                    f"tiers[{tier_name!r}] contains unknown or invalid OSS backend target {entry!r}"
                )
        elif entry in backends:
            raise ValueError(
                f"tiers[{tier_name!r}] contains bare backend target {entry!r}; "
                f"expected canonical 'oss:{entry}'"
            )
        elif entry.startswith("tier:"):
            raise ValueError(f"tiers[{tier_name!r}] contains invalid nested tier target {entry!r}")

    updated_tier_list: list[str] = [canonical_target]
    for entry in previous_tier:
        if entry != canonical_target and entry not in updated_tier_list:
            updated_tier_list.append(entry)

    backup_path = _plan_backup_path(
        config_path,
        previous_sha=previous_sha,
        raw_bytes=raw_bytes,
        backup_dir=backup_dir,
    )
    for other in disjoint_paths:
        other_path = Path(other)
        if _paths_collide(config_path, other_path):
            raise ValueError(f"router config path collides with {other_path}")
        if _paths_collide(backup_path, other_path):
            raise ValueError(f"backup path {backup_path} collides with {other_path}")

    # Write durable rollback snapshot (file AND parent dir fsync required) BEFORE
    # mutating the live router config.
    backup_path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write_bytes(backup_path, raw_bytes, require_dir_fsync=True)

    updated_config = dict(config)
    updated_tiers = dict(tiers)
    updated_tiers[tier_name] = updated_tier_list
    updated_config["tiers"] = updated_tiers

    updated_bytes = (json.dumps(updated_config, indent=2, allow_nan=False) + "\n").encode("utf-8")
    updated_sha = _atomic_write_bytes(config_path, updated_bytes, require_dir_fsync=True)

    return RouterPromotionResult(
        router_config_path=str(config_path),
        backup_path=str(backup_path),
        tier_name=tier_name,
        candidate_arm=decision.candidate_arm,
        candidate_backend_id=canonical_target,
        previous_tier=previous_tier,
        updated_tier=tuple(updated_tier_list),
        previous_sha256=previous_sha,
        updated_sha256=updated_sha,
    )


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for ``python3 -m swarmlab.rsi.promotion_gate``."""
    parser = argparse.ArgumentParser(
        prog="swarmlab.rsi.promotion_gate",
        description=(
            "Deterministic fail-closed model promotion gate over SwarmLab bakeoff reports "
            "with optional atomic router config promotion."
        ),
    )
    parser.add_argument(
        "--report",
        required=True,
        help="Primary bakeoff report JSON path.",
    )
    parser.add_argument(
        "--baseline-arm",
        required=True,
        help="Name of the baseline (control) arm in the bakeoff report.",
    )
    parser.add_argument(
        "--candidate-arm",
        required=True,
        help="Name of the candidate arm being evaluated for promotion.",
    )
    parser.add_argument(
        "--holdout-report",
        action="append",
        default=[],
        dest="holdout_reports",
        help="Optional holdout pack bakeoff report JSON path (repeatable).",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.05,
        help="Significance level for one-sided paired randomization test (default: 0.05).",
    )
    parser.add_argument(
        "--min-nonzero-pairs",
        type=int,
        default=5,
        help="Minimum nonzero paired differences required on primary report (default: 5).",
    )
    parser.add_argument(
        "--min-relative-gain",
        type=float,
        default=0.0,
        help="Minimum mean relative improvement gain over baseline arm (default: 0.0).",
    )
    parser.add_argument(
        "--max-holdout-regression-ratio",
        type=float,
        default=0.0,
        help="Maximum tolerated regression on any holdout pack (default: 0.0).",
    )
    parser.add_argument(
        "--require-holdout",
        action="store_true",
        help="Fail closed (REJECT) if no --holdout-report is provided.",
    )
    parser.add_argument(
        "--max-candidate-error-rate",
        type=float,
        default=0.05,
        help="Maximum allowed candidate pool/infra error rate (default: 0.05).",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Optional output path to atomically write the PromotionDecision JSON.",
    )
    parser.add_argument(
        "--router-config",
        default=None,
        help="Path to router backends JSON config (e.g. oss_backends.json).",
    )
    parser.add_argument(
        "--tier",
        default=None,
        help="Target tier name inside router config 'tiers' (e.g. tier:oss-fast).",
    )
    parser.add_argument(
        "--candidate-backend",
        default=None,
        help="Candidate backend ID to promote to index 0 of --tier (e.g. oss:qwen-ft-v2).",
    )
    parser.add_argument(
        "--arm-backend",
        action="append",
        default=[],
        dest="arm_backends",
        help="Explicit ARM=BACKEND binding mapping evaluated arm names to router backend IDs (repeatable).",
    )
    parser.add_argument(
        "--backup-dir",
        default=None,
        help="Optional directory for durable rollback backup snapshots of --router-config.",
    )
    parser.add_argument(
        "--apply-on-promote",
        action="store_true",
        help="Atomically update --router-config when verdict is PROMOTE.",
    )
    return parser


def _parse_arm_backend_bindings(entries: Sequence[str]) -> dict[str, str] | None:
    if not entries:
        return None
    mapping: dict[str, str] = {}
    for raw in entries:
        arm, sep, backend = raw.partition("=")
        arm = arm.strip()
        backend = backend.strip()
        if not sep or not arm or not backend:
            raise ValueError(f"invalid --arm-backend binding (expected ARM=BACKEND): {raw!r}")
        if arm in mapping and mapping[arm] != backend:
            raise ValueError(
                f"conflicting --arm-backend bindings for arm {arm!r}: {mapping[arm]!r} vs {backend!r}"
            )
        mapping[arm] = backend
    return mapping


def _validate_cli_path_disjointness(
    *,
    report_path: Path,
    holdout_paths: Sequence[Path],
    out_path: Path | None,
    router_config_path: Path | None,
    backup_dir_path: Path | None,
) -> None:
    """Fail closed before any read/write if CLI output/mutation paths collide with inputs or each other."""
    for p in (report_path, *holdout_paths):
        _refuse_symlinks_in_path(p)
    for opt_p in (out_path, router_config_path, backup_dir_path):
        if opt_p is not None:
            _refuse_symlinks_in_path(opt_p)

    input_paths: list[tuple[str, Path]] = [("report", report_path)]
    for idx, hp in enumerate(holdout_paths):
        input_paths.append((f"holdout_report[{idx}]", hp))

    if out_path is not None:
        for label, inp in input_paths:
            if _paths_collide(out_path, inp):
                raise ValueError(f"--out path collides with --{label}: {out_path}")
        if router_config_path is not None and _paths_collide(out_path, router_config_path):
            raise ValueError(f"--out path collides with --router-config: {out_path}")
        if backup_dir_path is not None and _paths_collide(out_path, backup_dir_path):
            raise ValueError(f"--out path collides with --backup-dir: {out_path}")

    if router_config_path is not None:
        for label, inp in input_paths:
            if _paths_collide(router_config_path, inp):
                raise ValueError(
                    f"--router-config path collides with --{label}: {router_config_path}"
                )
        if backup_dir_path is not None and _paths_collide(router_config_path, backup_dir_path):
            raise ValueError(
                f"--router-config path collides with --backup-dir: {router_config_path}"
            )

    if backup_dir_path is not None:
        for label, inp in input_paths:
            if _paths_collide(backup_dir_path, inp):
                raise ValueError(f"--backup-dir path collides with --{label}: {backup_dir_path}")


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for evaluating bakeoff reports and optionally promoting a router tier."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    apply_on_promote = bool(args.apply_on_promote)
    router_config = cast(str | None, args.router_config)
    tier_name = cast(str | None, args.tier)
    candidate_backend = cast(str | None, args.candidate_backend)
    out_path_str = cast(str | None, args.out)
    backup_dir_str = cast(str | None, args.backup_dir)
    if apply_on_promote and (not router_config or not tier_name or not candidate_backend):
        parser.error("--apply-on-promote requires --router-config, --tier, and --candidate-backend")

    try:
        report_path = Path(cast(str, args.report))
        holdout_paths = [Path(p) for p in cast(list[str], args.holdout_reports)]
        out_path = Path(out_path_str) if out_path_str is not None else None
        router_config_path = Path(router_config) if router_config is not None else None
        backup_dir_path = Path(backup_dir_str) if backup_dir_str is not None else None

        _validate_cli_path_disjointness(
            report_path=report_path,
            holdout_paths=holdout_paths,
            out_path=out_path,
            router_config_path=router_config_path,
            backup_dir_path=backup_dir_path,
        )
        arm_to_backend = _parse_arm_backend_bindings(cast(list[str], args.arm_backends))

        policy = PromotionPolicy(
            baseline_arm=cast(str, args.baseline_arm),
            candidate_arm=cast(str, args.candidate_arm),
            alpha=cast(float, args.alpha),
            min_nonzero_pairs=cast(int, args.min_nonzero_pairs),
            min_relative_gain=cast(float, args.min_relative_gain),
            max_holdout_regression_ratio=cast(float, args.max_holdout_regression_ratio),
            require_holdout=bool(args.require_holdout),
            max_candidate_error_rate=cast(float, args.max_candidate_error_rate),
        )
        primary_obj, primary_sha, _ = load_strict_json_file(report_path)
        holdout_objs: list[dict[str, object]] = []
        holdout_shas: list[str] = []
        for h_path in holdout_paths:
            h_obj, h_sha, _ = load_strict_json_file(h_path)
            holdout_objs.append(h_obj)
            holdout_shas.append(h_sha)

        decision = evaluate_promotion(
            primary_obj,
            policy=policy,
            holdout_reports=holdout_objs,
            primary_digest=primary_sha,
            holdout_digests=holdout_shas,
        )

        output_payload: dict[str, object] = decision.to_dict()
        if apply_on_promote and decision.verdict == "PROMOTE":
            assert router_config_path is not None
            assert tier_name is not None
            assert candidate_backend is not None
            disjoint: list[Path] = [report_path, *holdout_paths]
            if out_path is not None:
                disjoint.append(out_path)
            promo_result = apply_router_promotion(
                router_config_path,
                tier_name=tier_name,
                candidate_backend_id=candidate_backend,
                decision=decision,
                backup_dir=backup_dir_path,
                arm_to_backend=arm_to_backend,
                disjoint_paths=disjoint,
            )
            output_payload["router_promotion"] = promo_result.to_dict()

        if out_path is not None:
            encoded = (
                json.dumps(output_payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
            ).encode("utf-8")
            _atomic_write_bytes(out_path, encoded)
    except (ValueError, OSError, OverflowError, RecursionError) as exc:
        parser.error(str(exc))

    sys.stdout.write(json.dumps(output_payload, sort_keys=True, allow_nan=False) + "\n")
    if decision.verdict == "PROMOTE":
        return 0
    if decision.verdict == "INSUFFICIENT_DATA":
        return 3
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
