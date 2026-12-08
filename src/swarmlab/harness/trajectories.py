"""Trajectory construction, RLVR reward computation, and training JSONL export."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from swarmlab.contracts import (
    Attempt,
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


class TrajectoryStore:
    """Append-only one-file-per-record trajectory store under ledger/trajectories/."""

    def __init__(self, root: Path) -> None:
        self._root = root
        self._trajectories_dir = root / "ledger" / "trajectories"

    @property
    def trajectories_dir(self) -> Path:
        return self._trajectories_dir

    def save(self, record: TrajectoryRecord, *, scrub_on_fly: bool = False) -> Path:
        """Persist a single scrubbed TrajectoryRecord to its content-addressed JSONL file."""
        scrubbed = _prepare_scrubbed_records([record], scrub_on_fly=scrub_on_fly)[0]
        self._trajectories_dir.mkdir(parents=True, exist_ok=True)
        path = self._trajectories_dir / f"{scrubbed.trajectory_id}.jsonl"
        line = json.dumps(scrubbed.model_dump(mode="json"), sort_keys=True) + "\n"
        path.write_text(line, encoding="utf-8")
        return path

    def load_all(self) -> list[TrajectoryRecord]:
        """Load all TrajectoryRecord files sorted deterministically by filename."""
        if not self._trajectories_dir.exists():
            return []
        loaded: list[TrajectoryRecord] = []
        for path in sorted(self._trajectories_dir.glob("*.jsonl")):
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
        scrub_on_fly: bool = False,
    ) -> int:
        """Pair winning vs losing trajectories on the same (problem_id, base_sha) for DPO/SFT."""
        prepared = _prepare_scrubbed_records(records, scrub_on_fly=scrub_on_fly)
        grouped: dict[tuple[str, str], list[TrajectoryRecord]] = defaultdict(list)
        for rec in prepared:
            grouped[(rec.problem_id, rec.base_sha)].append(rec)

        pairs: list[tuple[float, str, str, dict[str, object]]] = []
        for (problem_id, base_sha), group in sorted(grouped.items()):
            winners = [rec for rec in group if rec.verdict is Verdict.PASS]
            for winner in winners:
                for loser in group:
                    if winner.trajectory_id == loser.trajectory_id:
                        continue
                    if winner.reward_scalar <= loser.reward_scalar:
                        continue
                    if winner.patch_diff == loser.patch_diff:
                        continue
                    margin = round(winner.reward_scalar - loser.reward_scalar, 12)
                    pair_payload: dict[str, object] = {
                        "prompt_sha256": winner.prompt_sha256,
                        "chosen_patch": winner.patch_diff,
                        "rejected_patch": loser.patch_diff,
                        "reward_margin": margin,
                        "problem_id": problem_id,
                        "base_sha": base_sha,
                        "chosen_trajectory_id": winner.trajectory_id,
                        "rejected_trajectory_id": loser.trajectory_id,
                    }
                    pairs.append((-margin, winner.trajectory_id, loser.trajectory_id, pair_payload))

        pairs.sort(key=lambda item: (item[0], item[1], item[2]))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        lines = [json.dumps(item[3], sort_keys=True) for item in pairs]
        content = ("\n".join(lines) + "\n") if lines else ""
        out_path.write_text(content, encoding="utf-8")
        return len(pairs)
