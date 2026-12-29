"""Trajectory construction, RLVR reward computation, and training JSONL export."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path

from swarmlab.contracts import (
    Attempt,
    LedgerIntegrityError,
    LedgerStore,
    MetricDirection,
    ToolStep,
    TrajectoryRecord,
    Verdict,
    VerificationReceipt,
    compute_trajectory_id,
    sha256_text,
)
from swarmlab.contracts.ledger import TRAJECTORIES_DIR
from swarmlab.contracts.preferences import preference_lines
from swarmlab.core.harness_grounding import (
    first_mismatch,
    may_scrub,
    readdress,
    reward_class,
    reward_classes,
)
from swarmlab.harness.scrub import scrub_text, scrub_trajectory

REWARD_HOSTILE = -1.0
REWARD_VACUOUS = -1.0
REWARD_ERROR = -0.5
REWARD_FAIL = 0.0
REWARD_PASS_NON_IMPROVING = 0.1
REWARD_PASS_DUPLICATE = 0.0
REWARD_PASS_BASELINE = 1.0
_REL_DELTA_FLOOR = 1e-9
# "improving" is the one class with a range: (1.0, 2.0], or 1.0 if the gain rounds away.
_FIXED_REWARDS = {
    "hostile": REWARD_HOSTILE,
    "vacuous": REWARD_VACUOUS,
    "error": REWARD_ERROR,
    "fail": REWARD_FAIL,
    "duplicate": REWARD_PASS_DUPLICATE,
    "baseline": REWARD_PASS_BASELINE,
    "flat": REWARD_PASS_NON_IMPROVING,
}


def compute_reward_scalar(
    verdict: Verdict,
    marginal_delta: float = 0.0,
    *,
    reference_best: float | None = None,
    promoted: bool = False,
    is_duplicate: bool = False,
) -> float:
    """Deterministic, bounded anti-gaming RLVR reward in ``[-1.0, 2.0]``.

    - ``REJECTED_HOSTILE`` and ``REJECTED_VACUOUS``: ``-1.0``
    - ``ERROR`` and ``TIMEOUT``: ``-0.5``
    - ``FAIL``: ``0.0``
    - ``PASS`` that strictly improves on a known frontier (``reference_best``
      set and ``marginal_delta > 0``): ``1.0 + clip(rel_delta, 0.0, 1.0)`` with
      ``rel_delta = marginal_delta / max(abs(reference_best), 1e-9)``, bounded
      in ``(1.0, 2.0]`` so GRPO group normalization is stable across problems
      with different metric units
    - ``PASS`` that establishes the first frontier (``promoted`` with no
      ``reference_best``, ``marginal_delta == 0``): ``1.0``
    - ``PASS`` that is a duplicate or no-op patch (``is_duplicate``): ``0.0``
    - any other ``PASS`` (valid but non-improving): ``+0.1``

    A positive ``marginal_delta`` without a ``reference_best`` is inconsistent
    with Layer 0 frontier semantics and raises ``ValueError`` (fail closed), as
    do negative or non-finite deltas.
    """
    if not math.isfinite(marginal_delta) or marginal_delta < 0.0:
        raise ValueError(f"marginal_delta must be finite and >= 0, got {marginal_delta!r}")
    earned = reward_class(
        verdict,
        improving=marginal_delta > 0.0,
        referenced=reference_best is not None,
        promoted=promoted,
        duplicate=is_duplicate,
    )
    if earned in _FIXED_REWARDS:
        return _FIXED_REWARDS[earned]
    if earned == "invalid" or reference_best is None:
        raise ValueError("marginal_delta > 0 requires a reference_best frontier value")
    if not math.isfinite(reference_best):
        raise ValueError(f"reference_best must be finite, got {reference_best!r}")
    rel_delta = marginal_delta / max(abs(reference_best), _REL_DELTA_FLOOR)
    return REWARD_PASS_BASELINE + min(1.0, max(0.0, rel_delta))


def reward_matches_record(record: TrajectoryRecord, *, tolerance: float) -> bool:
    """Whether ``compute_reward_scalar`` can give this reward for the stored verdict and delta.

    The reference metric, promotion and duplicate flags are not stored. So an improving
    reward is only held to the largest value its delta can earn, which is the one for a
    reference near zero. The choice between the non-improving PASS rewards stays unchecked.
    """
    reward, delta = record.reward_scalar, record.marginal_delta
    if not math.isfinite(reward) or not math.isfinite(delta) or delta < 0.0:
        return False
    ceiling = REWARD_PASS_BASELINE + min(1.0, delta / _REL_DELTA_FLOOR)
    return any(
        math.isclose(reward, _FIXED_REWARDS[name], abs_tol=tolerance)
        if name in _FIXED_REWARDS
        else REWARD_PASS_BASELINE - tolerance <= reward <= ceiling + tolerance
        for name in reward_classes(record.verdict, delta > 0.0)
    )


def prompt_sha256(prompt_text: str) -> str:
    """SHA-256 hex digest of the canonical (scrubbed) prompt text.

    This is the value stored in ``TrajectoryRecord.prompt_sha256`` and used to
    group GRPO rollouts and DPO pairs.
    """
    scrubbed_prompt, _ = scrub_text(prompt_text)
    return sha256_text(scrubbed_prompt)


def build_trajectory(
    attempt: Attempt,
    receipt: VerificationReceipt,
    steps: Sequence[ToolStep],
    prompt_text: str,
    marginal_delta: float = 0.0,
    *,
    reference_best: float | None = None,
    promoted: bool = False,
    is_duplicate: bool = False,
    recorded_at: datetime | None = None,
) -> TrajectoryRecord:
    """Build a deterministically scrubbed, content-addressed TrajectoryRecord.

    The identifier is computed by ``swarmlab.contracts.hashing.compute_trajectory_id``
    after scrubbing, and the record is bound to ``receipt.receipt_id``.
    """
    pairs = (
        ("Attempt", attempt.attempt_id, receipt.attempt_id),
        ("Problem", attempt.problem_id, receipt.problem_id),
    )
    mismatch = first_mismatch(pairs)
    if mismatch is not None:
        left, right = next((a, b) for name, a, b in pairs if name == mismatch)
        raise ValueError(f"{mismatch} ID mismatch: attempt={left} receipt={right}")

    reward_scalar = compute_reward_scalar(
        receipt.verdict,
        marginal_delta,
        reference_best=reference_best,
        promoted=promoted,
        is_duplicate=is_duplicate,
    )
    timestamp = recorded_at if recorded_at is not None else datetime.now(UTC)

    draft = TrajectoryRecord(
        trajectory_id="0" * 64,
        attempt_id=attempt.attempt_id,
        problem_id=attempt.problem_id,
        base_sha=attempt.base_sha,
        prompt_sha256=prompt_sha256(prompt_text),
        receipt_id=receipt.receipt_id,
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
    return scrubbed.model_copy(update={"trajectory_id": compute_trajectory_id(scrubbed)})


def _prepare_scrubbed_records(
    records: Sequence[TrajectoryRecord],
    *,
    scrub_on_fly: bool,
) -> list[TrajectoryRecord]:
    prepared: list[TrajectoryRecord] = []
    for record in records:
        if not may_scrub(record.scrubbed, scrub_on_fly):
            raise ValueError(
                f"Refusing to export unscrubbed trajectory {record.trajectory_id}; "
                "scrub it first or pass scrub_on_fly=True"
            )
        # Also for scrubbed records: an idempotent defense-in-depth pass.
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


class TrajectoryStore:
    """Thin trajectory-only facade over :class:`swarmlab.contracts.LedgerStore`.

    Delegation:

    - ``save`` scrubs (defense in depth), validates the ID, then calls
      ``LedgerStore.save_trajectory`` (atomic no-clobber ``os.link`` publish,
      idempotent identical writes, content-id verification).
    - ``load`` calls ``LedgerStore.load_trajectory``.
    - ``load_all`` calls ``LedgerStore.list_trajectories``.

    ``root`` is the ledger root, so records land at
    ``<root>/trajectories/<trajectory_id>.jsonl``, the same layout every other
    ledger consumer reads. Ledger integrity failures surface as
    :class:`TrajectoryIntegrityError` (a ``ValueError``) chained to the
    original ``LedgerError``.
    """

    def __init__(self, root: Path | LedgerStore) -> None:
        self._ledger = root if isinstance(root, LedgerStore) else LedgerStore(root)

    @property
    def ledger(self) -> LedgerStore:
        return self._ledger

    @property
    def trajectories_dir(self) -> Path:
        return self._ledger.root / TRAJECTORIES_DIR

    def save(self, record: TrajectoryRecord, *, scrub_on_fly: bool = False) -> Path:
        """Publish a scrubbed record without ever overwriting an existing file.

        Writing the same canonical bytes again is an idempotent no-op. Writing
        different content under an existing ID, or a record whose ID does not
        match its content, raises ``TrajectoryIntegrityError`` and leaves the
        stored file untouched.

        ``scrub_on_fly`` stores an unscrubbed record under the ID of its scrubbed
        content, because the ID covers the text and the flag. The given ID must
        always match the content as given: scrubbing maps many records to one, so a
        match after scrubbing proves nothing about the source.
        """
        scrubbed = _prepare_scrubbed_records([record], scrub_on_fly=scrub_on_fly)[0]
        address_ok = record.trajectory_id == compute_trajectory_id(record)
        if readdress(record.scrubbed, scrub_on_fly, address_ok):
            scrubbed = scrubbed.model_copy(
                update={"trajectory_id": compute_trajectory_id(scrubbed)}
            )
        elif not address_ok:
            raise TrajectoryIntegrityError(
                f"Refusing to overwrite or store trajectory {record.trajectory_id[:80]!r}: "
                "the ID does not match the content as given"
            )
        validate_trajectory_id(scrubbed.trajectory_id)
        try:
            return self._ledger.save_trajectory(scrubbed)
        except LedgerIntegrityError as exc:
            raise TrajectoryIntegrityError(
                f"Refusing to overwrite or store trajectory {scrubbed.trajectory_id}: {exc}"
            ) from exc

    def load(self, trajectory_id: str) -> TrajectoryRecord:
        """Load and verify one trajectory by ID."""
        validate_trajectory_id(trajectory_id)
        try:
            return self._ledger.load_trajectory(trajectory_id)
        except LedgerIntegrityError as exc:
            raise TrajectoryIntegrityError(str(exc)) from exc

    def load_all(self, problem_id: str | None = None) -> list[TrajectoryRecord]:
        """Load and verify all trajectories, sorted by ``trajectory_id``."""
        try:
            return self._ledger.list_trajectories(problem_id)
        except LedgerIntegrityError as exc:
            raise TrajectoryIntegrityError(str(exc)) from exc


class TrajectoryExporter:
    """Exporters producing scrubbed RLVR/GRPO and DPO/SFT preference-pair JSONL datasets."""

    @staticmethod
    def export_rlvr_jsonl(
        records: Sequence[TrajectoryRecord],
        out_path: Path,
        *,
        scrub_on_fly: bool = False,
    ) -> int:
        """Write scrubbed TrajectoryRecords as JSONL ready for GRPO/RLVR training.

        A row keeps the ID of its source record even if redaction changed it, so that
        release lineage still resolves. The pilot loader refuses such a row.
        """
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
        """Pair chosen vs rejected trajectories for DPO/SFT.

        Pairs form only within one ``(problem_id, base_sha, prompt_sha256)``
        group: two rollouts answered under different prompts are never paired.
        Every exported line carries the shared ``prompt_sha256`` (SHA-256 hex
        digest of the canonical scrubbed prompt text, see :func:`prompt_sha256`).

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
        lines = preference_lines(prepared, direction)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        content = ("\n".join(lines) + "\n") if lines else ""
        out_path.write_text(content, encoding="utf-8")
        return len(lines)
