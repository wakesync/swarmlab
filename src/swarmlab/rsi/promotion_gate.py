"""Deterministic fail-closed model promotion gate over SwarmLab bakeoff reports.

Consumes offline scoring reports emitted by ``swarmlab.rsi.bakeoff.report(...)``
plus optional holdout pack reports, renders an immutable ``PromotionDecision``,
and optionally applies an atomic, rollback-backed router promotion to an OSS
backends config (e.g. ``oss_backends.json``).

Fail-closed invariants:

- Missing baseline or candidate arm in primary or any holdout report -> ``REJECT``.
- Any non-finite metric (``NaN``, ``Inf``, ``-Inf``) or malformed report structure
  -> ``REJECT``.
- Candidate error rate exceeding ``max_candidate_error_rate`` -> ``REJECT``.
- Insufficient paired observations or ``nonzero_pairs < min_nonzero_pairs`` on
  the primary report -> ``INSUFFICIENT_DATA``.
- One-sided paired randomization ``p_value > alpha`` or ``mean_delta <= 0`` or
  ``mean_delta < min_relative_gain`` -> ``REJECT``.
- Missing holdout reports when ``require_holdout=True``, or ANY holdout pack
  regressing beyond ``max_holdout_regression_ratio`` -> ``REJECT``.
- ``apply_router_promotion`` refuses to mutate unless
  ``decision.verdict == "PROMOTE"``, refuses symlinks, parses strict JSON (no
  duplicate keys or non-finite constants), verifies ``candidate_backend_id`` is
  registered under ``backends`` (exact key or ``oss:<name>`` matching ``<name>``),
  writes a durable rollback backup snapshot before atomically updating
  ``tiers[tier_name]`` with ``candidate_backend_id`` at index 0 while preserving
  deduplicated existing entries as fallbacks.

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
import stat
import sys
import tempfile
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean
from typing import Final, Literal, cast

from swarmlab.rsi.bakeoff import paired_test

__all__ = [
    "DEFAULT_MAX_REPORT_BYTES",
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

type PromotionVerdict = Literal["PROMOTE", "REJECT", "INSUFFICIENT_DATA"]
type ReportSource = Literal["primary", "holdout"]


def _is_finite_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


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
    return json.loads(
        raw,
        parse_constant=_reject_non_finite_constant,
        object_pairs_hook=_strict_object_pairs_hook,
    )


def _refuse_symlinks_in_path(path: Path) -> None:
    for part in (*reversed(path.parents), path):
        if part.is_symlink():
            raise ValueError(f"refusing symlink path component: {part}")


def _read_bytes_nofollow(path: Path, *, max_bytes: int = DEFAULT_MAX_REPORT_BYTES) -> bytes:
    _refuse_symlinks_in_path(path)
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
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
    return obj, digest, raw_bytes


def _atomic_write_bytes(target: Path, data: bytes) -> str:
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

    dir_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    try:
        dir_fd = os.open(target.parent, dir_flags)
    except OSError:
        return hashlib.sha256(data).hexdigest()
    try:
        os.fsync(dir_fd)
    except OSError:
        pass
    finally:
        os.close(dir_fd)
    return hashlib.sha256(data).hexdigest()


def _report_digest(report: Mapping[str, object]) -> str:
    try:
        canonical = json.dumps(report, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError):
        canonical = json.dumps(
            report, sort_keys=True, separators=(",", ":"), allow_nan=True, default=str
        )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _contains_non_finite(value: object) -> bool:
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return False
    if isinstance(value, float):
        return not math.isfinite(value)
    if isinstance(value, int):
        return False
    if isinstance(value, Mapping):
        mapping = cast(Mapping[object, object], value)
        return any(_contains_non_finite(v) for v in mapping.values())
    if isinstance(value, (list, tuple)):
        seq = cast(Sequence[object], value)
        return any(_contains_non_finite(item) for item in seq)
    return False


@dataclass(frozen=True)
class PromotionPolicy:
    """Strict policy governing automated bakeoff model promotion."""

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
    candidate_error_rate: float | None
    pack_summaries: tuple[PackSummary, ...]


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


def _analyze_report_from_pools(
    *,
    pools_list: Sequence[object],
    policy: PromotionPolicy,
    source: ReportSource,
    report_index: int,
    candidate_arm_row: Mapping[str, object],
) -> _ReportAnalysis:
    indexed: dict[tuple[str, str, int], dict[str, object]] = {}
    pack_seeds: dict[str, set[int]] = defaultdict(set)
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
                None,
                (),
            )
        if arm not in (policy.baseline_arm, policy.candidate_arm):
            continue
        key = (arm, pack, seed)
        if key in indexed:
            return _ReportAnalysis(
                f"{source}[{report_index}]: duplicate pool entry for {key}",
                None,
                None,
                None,
                0,
                0,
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
                    None,
                    (),
                )
        indexed[key] = row
        pack_seeds[pack].add(seed)
        if arm == policy.candidate_arm:
            cand_total_pools += 1
            if not valid:
                cand_failed_pools += 1

    if not pack_seeds:
        return _ReportAnalysis(
            None,
            f"{source}[{report_index}]: no paired pools found for {policy.baseline_arm!r} vs {policy.candidate_arm!r}",
            None,
            None,
            0,
            0,
            None,
            (),
        )

    explicit_rate, rate_err = _extract_explicit_error_rate(candidate_arm_row)
    if rate_err is not None:
        return _ReportAnalysis(
            f"{source}[{report_index}]: {rate_err}", None, None, None, 0, 0, None, ()
        )

    pool_error_rate = cand_failed_pools / cand_total_pools if cand_total_pools > 0 else 1.0
    reported_failed = candidate_arm_row.get("failed_pools")
    if type(reported_failed) is int and reported_failed > cand_failed_pools:
        denom = max(cand_total_pools, reported_failed)
        pool_error_rate = max(pool_error_rate, reported_failed / denom)
    candidate_error_rate = (
        max(pool_error_rate, explicit_rate) if explicit_rate is not None else pool_error_rate
    )

    by_pack_deltas: dict[str, list[float]] = {}
    pack_summaries: list[PackSummary] = []
    all_seed_sets: list[set[int]] = []
    seed_to_deltas: dict[int, list[float]] = defaultdict(list)
    total_pairs = 0

    for pack in sorted(pack_seeds):
        seeds = sorted(pack_seeds[pack])
        all_seed_sets.append(set(seeds))
        deltas: list[float] = []
        base_vals: list[float] = []
        cand_vals: list[float] = []
        valid_pairs = 0
        failed_pairs = 0

        for seed in seeds:
            total_pairs += 1
            cand_row = indexed.get((policy.candidate_arm, pack, seed))
            base_row = indexed.get((policy.baseline_arm, pack, seed))
            if (
                cand_row is not None
                and base_row is not None
                and cand_row["valid"] is True
                and base_row["valid"] is True
            ):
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
                        total_pairs,
                        candidate_error_rate,
                        (),
                    )
                valid_pairs += 1
                base_vals.append(b_rel)
                cand_vals.append(c_rel)
            else:
                failed_pairs += 1
                base_rel_obj = (
                    base_row.get("relative_improvement", 0.0)
                    if base_row is not None and base_row.get("valid") is True
                    else 0.0
                )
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
                total_pairs=len(seeds),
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

    # Aggregate paired deltas across packs per shared seed (matching bakeoff._comparison)
    # when all packs share the same paired seed grid; otherwise use all (pack, seed) pairs.
    if all_seed_sets and all(s == all_seed_sets[0] for s in all_seed_sets):
        overall_deltas = [fmean(seed_to_deltas[seed]) for seed in sorted(all_seed_sets[0])]
    else:
        overall_deltas = [d for pack in sorted(by_pack_deltas) for d in by_pack_deltas[pack]]

    overall = paired_test(
        overall_deltas, alpha=policy.alpha, min_nonzero_pairs=policy.min_nonzero_pairs
    )
    mean_delta = float(cast(float, overall["mean_delta"]))
    nonzero_pairs = int(cast(int, overall["nonzero"]))
    p_value = float(cast(float, overall["p_value"]))

    if not (math.isfinite(mean_delta) and math.isfinite(p_value)):
        return _ReportAnalysis(
            f"{source}[{report_index}]: non-finite overall statistical test output",
            None,
            None,
            None,
            nonzero_pairs,
            total_pairs,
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
        candidate_error_rate=candidate_error_rate,
        pack_summaries=tuple(pack_summaries),
    )


def _analyze_report_from_comparison(
    *,
    comparison: Mapping[str, object],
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
            None,
            (),
        )
    mean_delta = float(cast(int | float, raw_mean_delta))
    p_value = float(cast(int | float, raw_p_value))
    if not (0.0 <= p_value <= 1.0):
        return _ReportAnalysis(
            f"{source}[{report_index}]: p_value out of [0, 1]: {p_value}",
            None,
            None,
            None,
            raw_nonzero,
            0,
            None,
            (),
        )

    pairs_raw = _as_list(comparison.get("pairs"))
    failed_pairs_raw = _as_list(comparison.get("failed_pairs"))
    total_pairs = len(pairs_raw) if pairs_raw is not None else raw_nonzero
    failed_pair_count = len(failed_pairs_raw) if failed_pairs_raw is not None else 0

    explicit_rate, rate_err = _extract_explicit_error_rate(candidate_arm_row)
    if rate_err is not None:
        return _ReportAnalysis(
            f"{source}[{report_index}]: {rate_err}", None, None, None, 0, 0, None, ()
        )
    reported_failed = candidate_arm_row.get("failed_pools")
    failed_pools = reported_failed if type(reported_failed) is int and reported_failed >= 0 else 0
    pool_error_rate: float | None = None
    if total_pairs > 0:
        pool_error_rate = min(1.0, max(failed_pools, failed_pair_count) / total_pairs)
    elif failed_pools > 0 or failed_pair_count > 0:
        pool_error_rate = 1.0
    elif explicit_rate is None:
        pool_error_rate = 0.0
    if pool_error_rate is not None and explicit_rate is not None:
        candidate_error_rate: float | None = max(pool_error_rate, explicit_rate)
    else:
        candidate_error_rate = explicit_rate if explicit_rate is not None else pool_error_rate

    pack_summaries: list[PackSummary] = []
    pack_deltas_obj = _as_dict(comparison.get("pack_deltas"))
    if pack_deltas_obj is not None:
        for pack in sorted(pack_deltas_obj):
            raw_ds = _as_list(pack_deltas_obj[pack])
            if raw_ds is None or not raw_ds or not all(_is_finite_number(x) for x in raw_ds):
                return _ReportAnalysis(
                    f"{source}[{report_index}]: invalid or non-finite pack_deltas for {pack!r}",
                    None,
                    None,
                    None,
                    raw_nonzero,
                    total_pairs,
                    candidate_error_rate,
                    (),
                )
            ds = [float(cast(int | float, x)) for x in raw_ds]
            pt = paired_test(ds, alpha=policy.alpha, min_nonzero_pairs=policy.min_nonzero_pairs)
            pm = float(cast(float, pt["mean_delta"]))
            pn = int(cast(int, pt["nonzero"]))
            pp = float(cast(float, pt["p_value"]))
            pack_summaries.append(
                PackSummary(
                    pack=pack,
                    source=source,
                    report_index=report_index,
                    total_pairs=len(ds),
                    valid_pairs=len(ds),
                    failed_pairs=0,
                    nonzero_pairs=pn,
                    baseline_mean=None,
                    candidate_mean=None,
                    mean_delta=pm,
                    p_value=pp,
                    regressed=pm < -policy.max_holdout_regression_ratio,
                )
            )

    return _ReportAnalysis(
        error_reason=None,
        insufficient_reason=None,
        mean_delta=mean_delta,
        p_value=p_value,
        nonzero_pairs=raw_nonzero,
        total_pairs=total_pairs,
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
            None,
            (),
        )

    pools = _as_list(report.get("pools"))
    if pools is not None and len(pools) > 0:
        return _analyze_report_from_pools(
            pools_list=pools,
            policy=policy,
            source=source,
            report_index=report_index,
            candidate_arm_row=candidate_row,
        )

    # Fallback for summarized bakeoff reports without per-pool rows.
    control = report.get("control")
    comparisons = _as_dict(report.get("comparisons"))
    if (
        control == policy.baseline_arm
        and comparisons is not None
        and policy.candidate_arm in comparisons
    ):
        comp = _as_dict(comparisons.get(policy.candidate_arm))
        if comp is not None:
            return _analyze_report_from_comparison(
                comparison=comp,
                policy=policy,
                source=source,
                report_index=report_index,
                candidate_arm_row=candidate_row,
            )

    return _ReportAnalysis(
        None,
        f"{source}[{report_index}]: no paired pool or comparison data for {policy.baseline_arm!r} vs {policy.candidate_arm!r}",
        None,
        None,
        0,
        0,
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
        if primary.nonzero_pairs < policy.min_nonzero_pairs:
            insufficient_reasons.append(
                f"primary nonzero pairs ({primary.nonzero_pairs}) < "
                f"min_nonzero_pairs ({policy.min_nonzero_pairs})"
            )
        else:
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
        if h_res.pack_summaries:
            for ps in h_res.pack_summaries:
                if ps.valid_pairs == 0 and ps.failed_pairs > 0:
                    reject_reasons.append(f"holdout[{idx}] pack {ps.pack!r} has zero valid pairs")
                elif (
                    ps.mean_delta is not None
                    and ps.mean_delta < -policy.max_holdout_regression_ratio
                ):
                    reject_reasons.append(
                        f"holdout[{idx}] pack {ps.pack!r} regressed "
                        f"(mean_delta={ps.mean_delta:.6f} < -{policy.max_holdout_regression_ratio:.6f})"
                    )
        elif (
            h_res.mean_delta is not None and h_res.mean_delta < -policy.max_holdout_regression_ratio
        ):
            reject_reasons.append(
                f"holdout[{idx}] regressed "
                f"(mean_delta={h_res.mean_delta:.6f} < -{policy.max_holdout_regression_ratio:.6f})"
            )

    if reject_reasons:
        verdict: PromotionVerdict = "REJECT"
        reasons = tuple(reject_reasons + insufficient_reasons)
    elif insufficient_reasons:
        verdict = "INSUFFICIENT_DATA"
        reasons = tuple(insufficient_reasons)
    else:
        verdict = "PROMOTE"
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


def _backend_is_registered(backends: Mapping[str, object], candidate_backend_id: str) -> bool:
    if candidate_backend_id in backends:
        return True
    if candidate_backend_id.startswith("oss:"):
        short_name = candidate_backend_id.removeprefix("oss:")
        if short_name and short_name in backends:
            return True
    return False


def apply_router_promotion(
    router_config_path: Path | str,
    *,
    tier_name: str,
    candidate_backend_id: str,
    decision: PromotionDecision,
    backup_dir: Path | str | None = None,
) -> RouterPromotionResult:
    """Atomically promote ``candidate_backend_id`` to index 0 of ``tiers[tier_name]``.

    Refuses to mutate unless ``decision.verdict == "PROMOTE"``, refuses symlinks,
    validates strict JSON and backend registration, and writes a durable rollback
    backup before replacing ``router_config_path``.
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
    if not isinstance(tier_obj, str) or not tier_obj.strip():
        raise ValueError("tier_name must be a non-empty string")
    if not isinstance(cand_obj, str) or not cand_obj.strip():
        raise ValueError("candidate_backend_id must be a non-empty string")

    config_path = Path(router_config_path)
    config, previous_sha, raw_bytes = load_strict_json_file(config_path)

    backends = _as_dict(config.get("backends"))
    if backends is None:
        raise ValueError(f"router config {config_path} missing 'backends' object")
    if not _backend_is_registered(backends, candidate_backend_id):
        raise ValueError(
            f"candidate backend {candidate_backend_id!r} not found in router config 'backends'"
        )

    tiers = _as_dict(config.get("tiers"))
    if tiers is None:
        raise ValueError(f"router config {config_path} missing 'tiers' object")
    if tier_name not in tiers:
        raise ValueError(f"tier {tier_name!r} not found in router config 'tiers'")
    raw_tier_entries = _as_list(tiers[tier_name])
    if raw_tier_entries is None or not all(
        isinstance(item, str) and item.strip() for item in raw_tier_entries
    ):
        raise ValueError(f"tiers[{tier_name!r}] must be a list of non-empty backend strings")

    previous_tier = tuple(cast(list[str], raw_tier_entries))
    updated_tier_list: list[str] = [candidate_backend_id]
    for entry in previous_tier:
        if entry != candidate_backend_id and entry not in updated_tier_list:
            updated_tier_list.append(entry)

    # Write durable rollback snapshot BEFORE mutating the live router config.
    target_backup_dir = Path(backup_dir) if backup_dir is not None else config_path.parent
    _refuse_symlinks_in_path(target_backup_dir)
    if target_backup_dir.exists() and not target_backup_dir.is_dir():
        raise ValueError(f"backup_dir exists and is not a directory: {target_backup_dir}")
    target_backup_dir.mkdir(parents=True, exist_ok=True)
    backup_path = target_backup_dir / f"{config_path.name}.bak-{previous_sha[:16]}"
    if backup_path.is_symlink():
        raise ValueError(f"refusing symlink backup path: {backup_path}")
    if backup_path.exists():
        existing_backup = _read_bytes_nofollow(backup_path)
        if existing_backup != raw_bytes:
            # Extremely unlikely collision: pick a deterministic disambiguated backup name.
            backup_path = target_backup_dir / f"{config_path.name}.bak-{previous_sha}"
            if backup_path.is_symlink():
                raise ValueError(f"refusing symlink backup path: {backup_path}")
    _atomic_write_bytes(backup_path, raw_bytes)

    updated_config = dict(config)
    updated_tiers = dict(tiers)
    updated_tiers[tier_name] = updated_tier_list
    updated_config["tiers"] = updated_tiers

    updated_bytes = (json.dumps(updated_config, indent=2, allow_nan=False) + "\n").encode("utf-8")
    updated_sha = _atomic_write_bytes(config_path, updated_bytes)

    return RouterPromotionResult(
        router_config_path=str(config_path),
        backup_path=str(backup_path),
        tier_name=tier_name,
        candidate_backend_id=candidate_backend_id,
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


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for evaluating bakeoff reports and optionally promoting a router tier."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    apply_on_promote = bool(args.apply_on_promote)
    router_config = cast(str | None, args.router_config)
    tier_name = cast(str | None, args.tier)
    candidate_backend = cast(str | None, args.candidate_backend)
    if apply_on_promote and (not router_config or not tier_name or not candidate_backend):
        parser.error("--apply-on-promote requires --router-config, --tier, and --candidate-backend")

    try:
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
        primary_obj, primary_sha, _ = load_strict_json_file(cast(str, args.report))
        holdout_objs: list[dict[str, object]] = []
        holdout_shas: list[str] = []
        for h_path in cast(list[str], args.holdout_reports):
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
            assert router_config is not None
            assert tier_name is not None
            assert candidate_backend is not None
            promo_result = apply_router_promotion(
                router_config,
                tier_name=tier_name,
                candidate_backend_id=candidate_backend,
                decision=decision,
                backup_dir=cast(str | None, args.backup_dir),
            )
            output_payload["router_promotion"] = promo_result.to_dict()

        out_path = cast(str | None, args.out)
        if out_path is not None:
            encoded = (
                json.dumps(output_payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
            ).encode("utf-8")
            _atomic_write_bytes(Path(out_path), encoded)
    except ValueError as exc:
        parser.error(str(exc))

    sys.stdout.write(json.dumps(output_payload, sort_keys=True, allow_nan=False) + "\n")
    if decision.verdict == "PROMOTE":
        return 0
    if decision.verdict == "INSUFFICIENT_DATA":
        return 3
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
