"""Trajectory construction, RLVR reward computation, and training JSONL export."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path

from swarmlab.contracts import (
    Attempt,
    MetricDirection,
    ToolStep,
    TrajectoryRecord,
    Verdict,
    VerificationReceipt,
)
from swarmlab.harness.scrub import scrub_text, scrub_trajectory


def compute_reward_scalar(verdict: Verdict, marginal_delta: float) -> float:
    """Compute a deterministic RLVR scalar reward from verdict and marginal frontier delta."""
    if verdict is Verdict.PASS:
        if marginal_delta > 0.0:
            return 1.0 + marginal_delta
        return 0.25
    if verdict is Verdict.FAIL:
        return 0.0
    if verdict in (Verdict.ERROR, Verdict.TIMEOUT):
        return -0.5
    if verdict is Verdict.REJECTED_HOSTILE:
        return -1.0
    raise ValueError(f"Unsupported verdict: {verdict}")


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _compute_trajectory_id(
    attempt_id: str,
    receipt_id: str,
    prompt_sha256: str,
    verdict: Verdict,
    metric_value: float | None,
    marginal_delta: float,
    patch_diff: str,
    steps: tuple[ToolStep, ...],
) -> str:
    canonical = json.dumps(
        {
            "attempt_id": attempt_id,
            "receipt_id": receipt_id,
            "prompt_sha256": prompt_sha256,
            "verdict": verdict.value,
            "metric_value": metric_value,
            "marginal_delta": marginal_delta,
            "patch_diff": patch_diff,
            "steps": [step.model_dump(mode="json") for step in steps],
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return _sha256_text(canonical)


def build_trajectory(
    attempt: Attempt,
    receipt: VerificationReceipt,
    steps: Sequence[ToolStep],
    prompt_text: str,
    marginal_delta: float = 0.0,
    *,
    recorded_at: datetime | None = None,
) -> TrajectoryRecord:
    """Build a deterministically scrubbed TrajectoryRecord from an attempt and receipt."""
    if attempt.attempt_id != receipt.attempt_id:
        raise ValueError(
            f"Attempt ID mismatch: attempt={attempt.attempt_id} receipt={receipt.attempt_id}"
        )
    if attempt.problem_id != receipt.problem_id:
        raise ValueError(
            f"Problem ID mismatch: attempt={attempt.problem_id} receipt={receipt.problem_id}"
        )

    scrubbed_prompt, _ = scrub_text(prompt_text)
    prompt_sha256 = _sha256_text(scrubbed_prompt)
    reward_scalar = compute_reward_scalar(receipt.verdict, marginal_delta)
    timestamp = recorded_at if recorded_at is not None else datetime.now(UTC)

    draft = TrajectoryRecord(
        trajectory_id="0" * 64,
        attempt_id=attempt.attempt_id,
        problem_id=attempt.problem_id,
        base_sha=attempt.base_sha,
        prompt_sha256=prompt_sha256,
        model=attempt.model,
        steps=tuple(steps),
        patch_diff=attempt.patch_diff,
        verdict=receipt.verdict,
        metric_value=receipt.metric_value,
        marginal_delta=marginal_delta,
        reward_scalar=reward_scalar,
        scrubbed=False,
        recorded_at=timestamp,
    )
    scrubbed = scrub_trajectory(draft)
    trajectory_id = _compute_trajectory_id(
        attempt_id=scrubbed.attempt_id,
        receipt_id=receipt.receipt_id,
        prompt_sha256=scrubbed.prompt_sha256,
        verdict=scrubbed.verdict,
        metric_value=scrubbed.metric_value,
        marginal_delta=scrubbed.marginal_delta,
        patch_diff=scrubbed.patch_diff,
        steps=scrubbed.steps,
    )
    return scrubbed.model_copy(update={"trajectory_id": trajectory_id})


def _prepare_scrubbed_records(
    records: Sequence[TrajectoryRecord],
    *,
    scrub_on_fly: bool,
) -> list[TrajectoryRecord]:
    prepared: list[TrajectoryRecord] = []
    for record in records:
        if not record.scrubbed:
            if not scrub_on_fly:
                raise ValueError(
                    f"Refusing to export unscrubbed trajectory {record.trajectory_id}; "
                    "scrub it first or pass scrub_on_fly=True"
                )
            prepared.append(scrub_trajectory(record))
        else:
            # Idempotent defense-in-depth pass guarantees no raw secrets reach disk.
            prepared.append(scrub_trajectory(record))
    return prepared


_SAFE_TRAJECTORY_ID_RE = re.compile(r"[A-Za-z0-9._-]{16,128}")
_CANONICAL_TRAJECTORY_ID_RE = re.compile(r"[0-9a-f]{64}")


class TrajectoryIntegrityError(ValueError):
    """Raised when a trajectory ID is unsafe or a stored record would be altered."""


def validate_trajectory_id(trajectory_id: str) -> str:
    """Return ``trajectory_id`` if it is a safe, canonical SHA-256 hex digest.

    Rejects path separators, ``..``, leading dots, NUL bytes, characters outside
    ``[A-Za-z0-9._-]``, and anything other than the 64-char lowercase hex digest
    emitted by ``build_trajectory``.
    """
    if (
        not trajectory_id
        or "/" in trajectory_id
        or "\\" in trajectory_id
        or "\x00" in trajectory_id
        or ".." in trajectory_id
        or trajectory_id.startswith(".")
        or not _SAFE_TRAJECTORY_ID_RE.fullmatch(trajectory_id)
    ):
        raise TrajectoryIntegrityError(f"Unsafe trajectory_id: {trajectory_id[:80]!r}")
    if not _CANONICAL_TRAJECTORY_ID_RE.fullmatch(trajectory_id):
        raise TrajectoryIntegrityError(
            f"trajectory_id is not a canonical lowercase SHA-256 hex digest: {trajectory_id!r}"
        )
    return trajectory_id


def _canonical_record_bytes(record: TrajectoryRecord) -> bytes:
    return (json.dumps(record.model_dump(mode="json"), sort_keys=True) + "\n").encode("utf-8")


class TrajectoryStore:
    """Append-only one-file-per-record trajectory store under ledger/trajectories/."""

    def __init__(self, root: Path) -> None:
        self._root = root
        self._trajectories_dir = root / "ledger" / "trajectories"

    @property
    def trajectories_dir(self) -> Path:
        return self._trajectories_dir

    def save(self, record: TrajectoryRecord, *, scrub_on_fly: bool = False) -> Path:
        """Atomically publish a scrubbed record to ``<trajectory_id>.jsonl`` without overwriting.

        Writing the same canonical bytes again is an idempotent no-op. Writing different
        content under an existing ID raises ``TrajectoryIntegrityError`` and leaves the
        stored file untouched.
        """
        scrubbed = _prepare_scrubbed_records([record], scrub_on_fly=scrub_on_fly)[0]
        trajectory_id = validate_trajectory_id(scrubbed.trajectory_id)
        payload = _canonical_record_bytes(scrubbed)
        self._trajectories_dir.mkdir(parents=True, exist_ok=True)
        path = self._trajectories_dir / f"{trajectory_id}.jsonl"

        fd, tmp_name = tempfile.mkstemp(
            dir=self._trajectories_dir, prefix=".pending-", suffix=".tmp"
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            try:
                os.link(tmp_path, path)
            except FileExistsError:
                if path.read_bytes() != payload:
                    raise TrajectoryIntegrityError(
                        f"Refusing to overwrite trajectory {trajectory_id}: "
                        "stored record has different content"
                    ) from None
        finally:
            tmp_path.unlink(missing_ok=True)
        return path

    def load_all(self) -> list[TrajectoryRecord]:
        """Load all TrajectoryRecord files sorted deterministically by filename."""
        if not self._trajectories_dir.exists():
            return []
        loaded: list[TrajectoryRecord] = []
        for path in sorted(self._trajectories_dir.glob("*.jsonl")):
            if path.name.startswith("."):
                continue
            for raw_line in path.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if line:
                    loaded.append(TrajectoryRecord.model_validate_json(line))
        return loaded


class TrajectoryExporter:
    """Exporters producing scrubbed RLVR/GRPO and DPO/SFT preference-pair JSONL datasets."""

    @staticmethod
    def export_rlvr_jsonl(
        records: Sequence[TrajectoryRecord],
        out_path: Path,
        *,
        scrub_on_fly: bool = False,
    ) -> int:
        """Write scrubbed TrajectoryRecords as JSONL ready for GRPO/RLVR training."""
        prepared = _prepare_scrubbed_records(records, scrub_on_fly=scrub_on_fly)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        lines = [json.dumps(rec.model_dump(mode="json"), sort_keys=True) for rec in prepared]
        content = ("\n".join(lines) + "\n") if lines else ""
        out_path.write_text(content, encoding="utf-8")
        return len(prepared)

    @staticmethod
    def export_preference_pairs_jsonl(
        records: Sequence[TrajectoryRecord],
        out_path: Path,
        *,
        direction: MetricDirection | Mapping[str, MetricDirection],
        scrub_on_fly: bool = False,
    ) -> int:
        """Pair chosen vs rejected trajectories on the same (problem_id, base_sha) for DPO/SFT.

        Preference uses absolute verified quality, never the marginal frontier reward:

        - A PASS with a finite ``metric_value`` beats any non-PASS trajectory.
        - Between two such PASS trajectories, the better metric in ``direction`` wins
          (higher for MAXIMIZE, lower for MINIMIZE). Ties are skipped.
        - PASS trajectories without a finite metric are never paired.
        - Two non-PASS trajectories are never paired.

        ``direction`` is one MetricDirection for every record or a mapping from
        problem_id to MetricDirection. A problem missing from the mapping raises ValueError.
        """
        prepared = _prepare_scrubbed_records(records, scrub_on_fly=scrub_on_fly)
        grouped: dict[tuple[str, str], list[TrajectoryRecord]] = defaultdict(list)
        for rec in prepared:
            grouped[(rec.problem_id, rec.base_sha)].append(rec)

        pairs: list[tuple[tuple[str, str, int, float, str, str], dict[str, object]]] = []
        for (problem_id, base_sha), group in sorted(grouped.items()):
            problem_direction = _resolve_direction(direction, problem_id)
            ordered = sorted(group, key=lambda rec: rec.trajectory_id)
            passes: list[tuple[TrajectoryRecord, float]] = []
            for rec in ordered:
                metric = _finite_pass_metric(rec)
                if metric is not None:
                    passes.append((rec, metric))
            non_passes = [rec for rec in ordered if rec.verdict is not Verdict.PASS]

            candidates: list[tuple[TrajectoryRecord, TrajectoryRecord, str, float | None]] = []
            for winner, w_metric in passes:
                for loser in non_passes:
                    candidates.append((winner, loser, "pass_over_non_pass", None))
                for other, o_metric in passes:
                    if _metric_beats(w_metric, o_metric, problem_direction):
                        margin = round(abs(w_metric - o_metric), 12)
                        candidates.append((winner, other, "metric", margin))

            for winner, loser, kind, margin in candidates:
                if winner.patch_diff == loser.patch_diff:
                    continue
                pair_payload: dict[str, object] = {
                    "prompt_sha256": winner.prompt_sha256,
                    "chosen_patch": winner.patch_diff,
                    "rejected_patch": loser.patch_diff,
                    "preference_kind": kind,
                    "direction": problem_direction.value,
                    "metric_margin": margin,
                    "chosen_verdict": winner.verdict.value,
                    "rejected_verdict": loser.verdict.value,
                    "chosen_metric": winner.metric_value,
                    "rejected_metric": loser.metric_value,
                    "problem_id": problem_id,
                    "base_sha": base_sha,
                    "chosen_trajectory_id": winner.trajectory_id,
                    "rejected_trajectory_id": loser.trajectory_id,
                }
                sort_key = (
                    problem_id,
                    base_sha,
                    0 if kind == "pass_over_non_pass" else 1,
                    -(margin if margin is not None else 0.0),
                    winner.trajectory_id,
                    loser.trajectory_id,
                )
                pairs.append((sort_key, pair_payload))

        pairs.sort(key=lambda item: item[0])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        lines = [json.dumps(item[1], sort_keys=True) for item in pairs]
        content = ("\n".join(lines) + "\n") if lines else ""
        out_path.write_text(content, encoding="utf-8")
        return len(pairs)


def _resolve_direction(
    direction: MetricDirection | Mapping[str, MetricDirection],
    problem_id: str,
) -> MetricDirection:
    if isinstance(direction, MetricDirection):
        return direction
    resolved = direction.get(problem_id)
    if resolved is None:
        raise ValueError(f"No metric direction supplied for problem {problem_id!r}")
    return resolved


def _finite_pass_metric(record: TrajectoryRecord) -> float | None:
    """Return the metric of a PASS with a finite metric, else None."""
    if record.verdict is not Verdict.PASS:
        return None
    value = record.metric_value
    if value is None or not math.isfinite(value):
        return None
    return value


def _metric_beats(candidate: float, other: float, direction: MetricDirection) -> bool:
    if direction is MetricDirection.MAXIMIZE:
        return candidate > other
    return candidate < other
