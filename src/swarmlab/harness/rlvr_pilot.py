"""Layer 1B Claim 1B RLVR / GRPO pilot dataset preparation and evaluation.

Implements the controlled RLVR/LoRA flywheel pilot specified in Task 006 and
Risk 3 of the realignment plan:

- Strict fail-closed hygiene on exported RLVR trajectories (scrubbed-only,
  content-addressed ``trajectory_id`` verification, canonical 64-hex Witness
  ``receipt_id`` + optional ledger cross-verification, verdict-to-reward band
  enforcement matching ``compute_reward_scalar``, duplicate JSON key rejection,
  residual secret scanning, Risk 1 audit provenance gating, and zero held-out
  task or content leakage).
- Deterministic offline group-normalized advantage computation within each
  ``(problem_id, base_sha, prompt_sha256)`` group, tracking informative,
  zero-variance, and undersized-dropped groups separately.
- Note on training formulation: ``build_grpo_training_examples`` computes
  offline group-normalized advantages over recorded trajectories (offline
  advantage-weighted RLVR), not on-policy GRPO rollouts; real policy training
  must also hydrate full task prompts rather than conditioning solely on
  problem identifiers and prompt digests.
- Frozen LoRA / GRPO training configuration bound to the prepared dataset's
  SHA-256 digest and explicit ``train`` vs ``held_out`` task partitions.
- Honest Claim 1B pre- vs. post-training held-out evaluation enforcing the
  Risk 3 kill criterion (``>= +5.0 pp`` verified pass@1 lift under the exact
  same Witness, clean ledger replay, full held-out coverage in live mode, and
  GPU cost bound against frontier inference when provided).

Layer invariant: imports strictly from ``swarmlab.contracts`` and sibling
``swarmlab.harness`` modules; never imports ``swarmlab.sandbox`` or
``swarmlab.adapters``.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import defaultdict
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, cast

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from swarmlab.contracts import (
    LedgerError,
    LedgerStore,
    TrajectoryRecord,
    Verdict,
    canonical_sha256,
    compute_receipt_id,
    compute_trajectory_id,
)
from swarmlab.harness.scrub import scrub_text
from swarmlab.harness.trajectories import (
    REWARD_ERROR,
    REWARD_FAIL,
    REWARD_HOSTILE,
    REWARD_MAX,
    REWARD_VACUOUS,
)

DEFAULT_KILL_THRESHOLD_PP = 5.0
DEFAULT_RISK1_MAX_VACUOUS_RATE = 0.05
MAX_RLVR_JSONL_BYTES = 64 * 1024 * 1024
MAX_JSONL_LINE_BYTES = 2 * 1024 * 1024
_STD_EPSILON = 1e-8
_REWARD_TOL = 1e-9
_MIN_LEAK_SNIPPET_CHARS = 24
_PILOT_MANIFEST_DOMAIN = "swarmlab:rlvr-pilot-manifest:v2"
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

type Claim1BStatus = Literal[
    "CLAIM_1B_SUPPORTED",
    "CLAIM_1B_NON_EVIDENTIARY",
    "CLAIM_1B_FALSIFIED_KILL_CRITERION",
]
type Risk1InputProvenance = Literal["audited", "unaudited_override"]
type EvalMode = Literal["live", "demo"]
type VerifierKind = Literal["dafny_cli", "custom_command", "demo_string_compare"]


class RlvrPilotError(ValueError):
    """Raised when RLVR pilot inputs violate split, scrubbing, or integrity rules."""


def _unique_object_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON key")
    return obj


def _parse_json_object(raw_text: str, *, context: str) -> dict[str, object]:
    try:
        parsed: object = json.loads(raw_text, object_pairs_hook=_unique_object_pairs)
    except (ValueError, RecursionError) as exc:
        raise RlvrPilotError(f"malformed JSON in {context}: {exc}") from exc
    if not isinstance(parsed, dict):
        raise RlvrPilotError(f"expected JSON object in {context}")
    return cast(dict[str, object], parsed)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _normalize_for_leak_check(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _validate_verdict_reward_band(record: TrajectoryRecord, *, lineno: int) -> None:
    """Enforce ``compute_reward_scalar`` reward bounds per Witness verdict fail-closed."""
    reward = record.reward_scalar
    if not math.isfinite(reward):
        raise RlvrPilotError(f"non-finite reward_scalar at line {lineno}: {reward!r}")
    if record.verdict is Verdict.REJECTED_HOSTILE:
        if not math.isclose(reward, REWARD_HOSTILE, abs_tol=_REWARD_TOL):
            raise RlvrPilotError(
                f"verdict/reward mismatch at line {lineno}: REJECTED_HOSTILE requires "
                f"reward={REWARD_HOSTILE}, got {reward!r}"
            )
        return
    if record.verdict is Verdict.REJECTED_VACUOUS:
        if not math.isclose(reward, REWARD_VACUOUS, abs_tol=_REWARD_TOL):
            raise RlvrPilotError(
                f"verdict/reward mismatch at line {lineno}: REJECTED_VACUOUS requires "
                f"reward={REWARD_VACUOUS}, got {reward!r}"
            )
        return
    if record.verdict in (Verdict.ERROR, Verdict.TIMEOUT):
        if not math.isclose(reward, REWARD_ERROR, abs_tol=_REWARD_TOL):
            raise RlvrPilotError(
                f"verdict/reward mismatch at line {lineno}: {record.verdict.value} requires "
                f"reward={REWARD_ERROR}, got {reward!r}"
            )
        return
    if record.verdict is Verdict.FAIL:
        if not math.isclose(reward, REWARD_FAIL, abs_tol=_REWARD_TOL):
            raise RlvrPilotError(
                f"verdict/reward mismatch at line {lineno}: FAIL requires "
                f"reward={REWARD_FAIL}, got {reward!r}"
            )
        return
    if record.verdict is Verdict.PASS:
        if reward < 0.0 - _REWARD_TOL or reward > REWARD_MAX + _REWARD_TOL:
            raise RlvrPilotError(
                f"verdict/reward mismatch at line {lineno}: PASS requires reward in "
                f"[0.0, {REWARD_MAX}], got {reward!r}"
            )
        return
    raise RlvrPilotError(f"unsupported verdict at line {lineno}: {record.verdict!r}")


def _verify_record_against_ledger(
    record: TrajectoryRecord,
    ledger: LedgerStore,
    *,
    lineno: int,
) -> None:
    """Cross-verify a trajectory's Witness receipt against a canonical LedgerStore."""
    if record.receipt_id is None:
        raise RlvrPilotError(f"missing receipt_id at line {lineno}")
    try:
        receipt = ledger.load_receipt(record.receipt_id)
    except LedgerError as exc:
        raise RlvrPilotError(
            f"receipt verification failed at line {lineno} for receipt_id={record.receipt_id}: "
            f"{exc}"
        ) from exc

    expected_receipt_id = compute_receipt_id(receipt)
    if receipt.receipt_id != expected_receipt_id:
        raise RlvrPilotError(
            f"ledger receipt content_id mismatch at line {lineno}: "
            f"declared={receipt.receipt_id} computed={expected_receipt_id}"
        )
    if receipt.attempt_id != record.attempt_id:
        raise RlvrPilotError(
            f"receipt attempt_id mismatch at line {lineno}: "
            f"trajectory={record.attempt_id} receipt={receipt.attempt_id}"
        )
    if receipt.problem_id != record.problem_id:
        raise RlvrPilotError(
            f"receipt problem_id mismatch at line {lineno}: "
            f"trajectory={record.problem_id!r} receipt={receipt.problem_id!r}"
        )
    if receipt.verdict is not record.verdict:
        raise RlvrPilotError(
            f"receipt verdict mismatch at line {lineno}: "
            f"trajectory={record.verdict.value} receipt={receipt.verdict.value}"
        )


def _assert_no_residual_secrets(record: TrajectoryRecord) -> None:
    """Fail closed if any text field in a supposedly scrubbed trajectory still contains secrets."""
    fields_to_check: list[tuple[str, str]] = [
        ("patch_diff", record.patch_diff),
        ("model.family", record.model.family),
        ("model.model_name", record.model.model_name),
    ]
    for idx, step in enumerate(record.steps):
        fields_to_check.append((f"steps[{idx}].tool_name", step.tool_name))
        fields_to_check.append((f"steps[{idx}].input_summary", step.input_summary))
        fields_to_check.append((f"steps[{idx}].output_summary", step.output_summary))
        if step.reasoning_content:
            fields_to_check.append((f"steps[{idx}].reasoning_content", step.reasoning_content))
    for field_name, text in fields_to_check:
        _, hits = scrub_text(text)
        if hits:
            raise RlvrPilotError(
                f"trajectory {record.trajectory_id} failed defense-in-depth secret check "
                f"in {field_name} ({hits} redaction hit(s))"
            )


def _assert_no_content_leakage(
    record: TrajectoryRecord,
    forbidden_snippets: Sequence[tuple[str, str]],
    *,
    lineno: int,
) -> None:
    """Reject any trajectory whose diff or step summaries contain held-out source text."""
    if not forbidden_snippets:
        return
    fields = [("patch_diff", record.patch_diff)]
    for idx, step in enumerate(record.steps):
        fields.append((f"steps[{idx}].input_summary", step.input_summary))
        fields.append((f"steps[{idx}].output_summary", step.output_summary))
        if step.reasoning_content:
            fields.append((f"steps[{idx}].reasoning_content", step.reasoning_content))
    for field_name, text in fields:
        # Keep the original view too: a leading operator can belong to the source.
        plain = _normalize_for_leak_check(text)
        unmarked = _normalize_for_leak_check(re.sub(r"(?m)^[+-]", "", text))
        for label, snippet in forbidden_snippets:
            if snippet in plain or snippet in unmarked:
                raise RlvrPilotError(
                    f"held-out content leakage detected at line {lineno} in {field_name} "
                    f"(matched held-out artifact {label!r})"
                )


class Risk1AuditAttestation(BaseModel):
    """Risk 1 JSON attestation bound to the RLVR file by SHA-256, not a digital signature."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source_jsonl_sha256: str = Field(min_length=64, max_length=64)
    status: Literal["audited", "not_audited"]
    audited_passes: int = Field(ge=0)
    vacuous_passes: int = Field(ge=0)
    vacuous_pass_rate: float = Field(ge=0.0, le=1.0)
    max_vacuous_rate: float = Field(default=DEFAULT_RISK1_MAX_VACUOUS_RATE, ge=0.0, le=1.0)
    grpo_export_frozen: bool
    passed: bool

    @model_validator(mode="after")
    def _validate_consistency(self) -> Risk1AuditAttestation:
        if not _HEX64_RE.fullmatch(self.source_jsonl_sha256):
            raise ValueError("source_jsonl_sha256 must be a 64-char hex digest")
        if self.vacuous_passes > self.audited_passes:
            raise ValueError("vacuous_passes cannot exceed audited_passes")
        if not math.isfinite(self.vacuous_pass_rate) or not math.isfinite(self.max_vacuous_rate):
            raise ValueError("vacuous rates must be finite")
        return self


def load_and_verify_risk1_audit(
    audit_path: Path,
    *,
    expected_source_sha256: str,
) -> tuple[Risk1AuditAttestation, str]:
    """Load a Risk 1 audit attestation JSON and verify it permits GRPO training."""
    if audit_path.is_symlink() or not audit_path.is_file():
        raise RlvrPilotError(f"invalid Risk 1 audit file: {audit_path}")
    raw_bytes = audit_path.read_bytes()
    if len(raw_bytes) > MAX_JSONL_LINE_BYTES:
        raise RlvrPilotError(f"Risk 1 audit file exceeds {MAX_JSONL_LINE_BYTES} bytes")
    audit_sha = _sha256_bytes(raw_bytes)
    raw_obj = _parse_json_object(raw_bytes.decode("utf-8"), context=audit_path.name)
    try:
        attestation = Risk1AuditAttestation.model_validate(raw_obj)
    except ValidationError as exc:
        raise RlvrPilotError(f"invalid Risk 1 audit schema: {exc}") from exc

    if attestation.source_jsonl_sha256 != expected_source_sha256:
        raise RlvrPilotError(
            "Risk 1 audit source_jsonl_sha256 mismatch: "
            f"audit={attestation.source_jsonl_sha256} actual={expected_source_sha256}"
        )
    if attestation.status != "audited":
        raise RlvrPilotError(f"Risk 1 audit status is {attestation.status!r}; expected 'audited'")
    if attestation.grpo_export_frozen:
        raise RlvrPilotError(
            "Risk 1 audit marks GRPO export as frozen; refusing to prepare dataset"
        )
    if not attestation.passed:
        raise RlvrPilotError("Risk 1 audit did not pass; refusing to prepare dataset")
    if attestation.vacuous_pass_rate > attestation.max_vacuous_rate + _REWARD_TOL:
        raise RlvrPilotError(
            f"Risk 1 vacuous_pass_rate ({attestation.vacuous_pass_rate:.4f}) exceeds "
            f"max_vacuous_rate ({attestation.max_vacuous_rate:.4f})"
        )
    if not attestation.audited_passes:
        raise RlvrPilotError("zero audited passes; use --allow-unaudited-input without an audit")
    computed_rate = attestation.vacuous_passes / attestation.audited_passes
    if not math.isclose(computed_rate, attestation.vacuous_pass_rate, abs_tol=1e-4):
        raise RlvrPilotError(
            f"Risk 1 vacuous_pass_rate ({attestation.vacuous_pass_rate}) disagrees with "
            f"vacuous_passes/audited_passes ({computed_rate:.6f})"
        )
    return attestation, audit_sha


class GrpoLoraConfig(BaseModel):
    """Frozen, reproducible hyperparameter manifest for the Claim 1B LoRA/GRPO pilot."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    base_model: str = Field(default="Qwen/Qwen2.5-Coder-7B-Instruct", min_length=1, max_length=256)
    lora_r: int = Field(default=16, ge=1, le=256)
    lora_alpha: int = Field(default=32, ge=1, le=512)
    lora_dropout: float = Field(default=0.05, ge=0.0, lt=1.0)
    learning_rate: float = Field(default=5e-5, gt=0.0, le=1e-2)
    num_epochs: int = Field(default=2, ge=1, le=20)
    batch_size: int = Field(default=4, ge=1, le=256)
    group_size: int = Field(default=4, ge=2, le=64)
    kl_beta: float = Field(default=0.04, ge=0.0, le=1.0)
    max_seq_length: int = Field(default=4096, ge=256, le=32768)
    seed: int = Field(default=42, ge=0, le=2**31 - 1)

    @model_validator(mode="after")
    def _check_finite(self) -> GrpoLoraConfig:
        if not self.base_model.strip():
            raise ValueError("base_model must be non-empty")
        for name, value in (
            ("lora_dropout", self.lora_dropout),
            ("learning_rate", self.learning_rate),
            ("kl_beta", self.kl_beta),
        ):
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
        return self


class GrpoTrainingExample(BaseModel):
    """Single offline group-normalized RLVR training row derived from a scrubbed trajectory."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    group_id: str = Field(min_length=64, max_length=64)
    trajectory_id: str = Field(min_length=64, max_length=64)
    attempt_id: str = Field(min_length=64, max_length=64)
    receipt_id: str = Field(min_length=64, max_length=64)
    problem_id: str = Field(min_length=1)
    base_sha: str = Field(min_length=1)
    prompt_sha256: str = Field(min_length=64, max_length=64)
    source_model: str = Field(min_length=1)
    verdict: Verdict
    reward: float
    group_mean_reward: float
    group_std_reward: float
    advantage: float
    has_learning_signal: bool
    repair_turns: int = Field(ge=0)
    prompt: str = Field(min_length=1)
    completion: str = Field(min_length=1)


class GrpoDatasetManifest(BaseModel):
    """Tamper-evident manifest binding prepared GRPO training rows to split, provenance & config."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: str = Field(default=_PILOT_MANIFEST_DOMAIN)
    created_at: datetime
    source_jsonl_sha256: str = Field(min_length=64, max_length=64)
    prepared_jsonl_sha256: str = Field(min_length=64, max_length=64)
    risk1_audit_status: Risk1InputProvenance
    risk1_audit_sha256: str | None = Field(default=None, min_length=64, max_length=64)
    allow_unaudited_input: bool
    ledger_verified: bool
    train_problem_ids: tuple[str, ...]
    held_out_problem_ids: tuple[str, ...]
    loaded_records: int = Field(ge=0)
    emitted_records: int = Field(ge=0)
    dropped_records: int = Field(ge=0)
    total_records: int = Field(ge=0)
    total_groups: int = Field(ge=0)
    informative_groups: int = Field(ge=0)
    zero_variance_groups: int = Field(ge=0)
    undersized_groups_dropped: int = Field(ge=0)
    verdict_counts: dict[str, int]
    mean_reward: float
    min_reward: float
    max_reward: float
    config: GrpoLoraConfig

    @model_validator(mode="after")
    def _check_invariants(self) -> GrpoDatasetManifest:
        overlap = sorted(set(self.train_problem_ids) & set(self.held_out_problem_ids))
        if overlap:
            raise ValueError(f"train and held_out problem_ids overlap: {overlap}")
        if self.emitted_records != self.total_records:
            raise ValueError("emitted_records must equal total_records")
        if self.emitted_records + self.dropped_records != self.loaded_records:
            raise ValueError("emitted_records + dropped_records must equal loaded_records")
        if (
            self.informative_groups + self.zero_variance_groups + self.undersized_groups_dropped
            != self.total_groups
        ):
            raise ValueError(
                "informative_groups + zero_variance_groups + undersized_groups_dropped "
                "must equal total_groups"
            )
        if self.risk1_audit_status == "audited" and self.risk1_audit_sha256 is None:
            raise ValueError("audited manifest must record risk1_audit_sha256")
        if self.risk1_audit_status == "unaudited_override" and not self.allow_unaudited_input:
            raise ValueError("unaudited_override requires allow_unaudited_input=True")
        return self


class GrpoGroupingResult(BaseModel):
    """Result of offline GRPO group normalization with explicit split counters."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    examples: tuple[GrpoTrainingExample, ...]
    informative_groups: int = Field(ge=0)
    zero_variance_groups: int = Field(ge=0)
    undersized_groups_dropped: int = Field(ge=0)
    dropped_records: int = Field(ge=0)


def _format_training_prompt(record: TrajectoryRecord) -> str:
    """Build deterministic prompt stub strictly from scrubbed trajectory metadata.

    Caveat: TrajectoryRecord stores ``prompt_sha256`` rather than raw prompt
    text. Before live policy training, a training loader should hydrate the
    canonical task prompt verified against ``prompt_sha256`` so the policy
    conditions on task text rather than opaque identifiers.
    """
    lines = [
        f"Problem: {record.problem_id}",
        f"Base commit: {record.base_sha}",
        f"Prompt digest: {record.prompt_sha256}",
        "Task: Produce a unified diff that resolves all verifier diagnostics without weakening specifications.",
    ]
    return "\n".join(lines)


def _format_training_completion(record: TrajectoryRecord) -> str:
    """Encode repair tool steps + final unified diff so RLVR learns verifier-guided repair."""
    sections: list[str] = []
    for idx, step in enumerate(record.steps, start=1):
        sections.append(
            f"[turn {idx} | tool={step.tool_name}]\n"
            f"input: {step.input_summary}\n"
            f"output: {step.output_summary}"
        )
    diff_body = record.patch_diff.strip() or "<empty-diff>"
    sections.append(f"[final_diff]\n{diff_body}")
    return "\n\n".join(sections)


def load_verified_rlvr_trajectories(
    jsonl_path: Path,
    *,
    held_out_problem_ids: Sequence[str],
    allowed_train_problem_ids: Sequence[str] | None = None,
    held_out_forbidden_texts: Sequence[tuple[str, str]] = (),
    ledger: LedgerStore | None = None,
    max_bytes: int = MAX_RLVR_JSONL_BYTES,
) -> tuple[tuple[TrajectoryRecord, ...], str]:
    """Load and verify scrubbed RLVR trajectories JSONL fail-closed.

    Enforces:
    - Regular non-symlink file within ``max_bytes``.
    - No duplicate JSON keys or malformed records.
    - ``record.scrubbed is True`` and zero defense-in-depth secret hits.
    - Canonical 64-hex ``receipt_id`` plus optional ``LedgerStore`` receipt
      cross-verification (existence, content_id, attempt_id, problem_id, verdict).
    - Strict ``compute_reward_scalar`` reward bounds per Witness verdict.
    - ``record.trajectory_id == compute_trajectory_id(record)``.
    - No duplicate ``trajectory_id`` rows.
    - Zero held-out leakage by ``problem_id`` AND by normalized held-out source
      content when ``held_out_forbidden_texts`` is provided.
    - Optional allowlist enforcement when ``allowed_train_problem_ids`` is given.
    """
    if jsonl_path.is_symlink():
        raise RlvrPilotError(f"refusing symlinked trajectory JSONL: {jsonl_path}")
    if not jsonl_path.is_file():
        raise RlvrPilotError(f"trajectory JSONL does not exist: {jsonl_path}")
    raw_bytes = jsonl_path.read_bytes()
    if len(raw_bytes) > max_bytes:
        raise RlvrPilotError(f"trajectory JSONL exceeds {max_bytes} bytes")
    source_sha = _sha256_bytes(raw_bytes)

    held_out_set = set(held_out_problem_ids)
    allowed_set = set(allowed_train_problem_ids) if allowed_train_problem_ids is not None else None
    if allowed_set is not None:
        overlap = sorted(held_out_set & allowed_set)
        if overlap:
            raise RlvrPilotError(f"train/held_out split overlap rejected fail-closed: {overlap}")

    normalized_forbidden: list[tuple[str, str]] = []
    for label, snippet in held_out_forbidden_texts:
        norm = _normalize_for_leak_check(snippet)
        if len(norm) >= _MIN_LEAK_SNIPPET_CHARS:
            normalized_forbidden.append((label, norm))

    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise RlvrPilotError(f"trajectory JSONL is not valid UTF-8: {exc}") from exc

    records: list[TrajectoryRecord] = []
    seen_ids: set[str] = set()
    for lineno, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        if len(line.encode("utf-8")) > MAX_JSONL_LINE_BYTES:
            raise RlvrPilotError(f"line {lineno} exceeds {MAX_JSONL_LINE_BYTES} bytes")
        raw_obj = _parse_json_object(line, context=f"{jsonl_path.name}:{lineno}")
        try:
            record = TrajectoryRecord.model_validate(raw_obj)
        except ValidationError as exc:
            raise RlvrPilotError(f"invalid TrajectoryRecord at line {lineno}: {exc}") from exc

        if not record.scrubbed:
            raise RlvrPilotError(
                f"refusing unscrubbed trajectory {record.trajectory_id} at line {lineno}"
            )
        if record.receipt_id is None or not _HEX64_RE.fullmatch(record.receipt_id):
            raise RlvrPilotError(
                f"refusing trajectory {record.trajectory_id} at line {lineno} without "
                "a canonical Witness receipt_id"
            )
        expected_id = compute_trajectory_id(record)
        if record.trajectory_id != expected_id:
            raise RlvrPilotError(
                f"trajectory_id mismatch at line {lineno}: "
                f"declared={record.trajectory_id} computed={expected_id}"
            )
        if record.trajectory_id in seen_ids:
            raise RlvrPilotError(f"duplicate trajectory_id {record.trajectory_id} at line {lineno}")
        seen_ids.add(record.trajectory_id)

        if record.problem_id in held_out_set:
            raise RlvrPilotError(
                f"held-out leakage detected at line {lineno}: "
                f"problem_id={record.problem_id!r} belongs to held_out split"
            )
        if allowed_set is not None and record.problem_id not in allowed_set:
            raise RlvrPilotError(
                f"trajectory at line {lineno} has problem_id={record.problem_id!r} "
                "outside allowed train split"
            )

        _validate_verdict_reward_band(record, lineno=lineno)
        if ledger is not None:
            _verify_record_against_ledger(record, ledger, lineno=lineno)
        _assert_no_residual_secrets(record)
        _assert_no_content_leakage(record, normalized_forbidden, lineno=lineno)
        records.append(record)

    if not records:
        raise RlvrPilotError("trajectory JSONL contains zero records")
    return tuple(records), source_sha


def build_grpo_training_examples(
    records: Sequence[TrajectoryRecord],
    *,
    min_group_size: int = 2,
) -> GrpoGroupingResult:
    """Group trajectories by ``(problem_id, base_sha, prompt_sha256)`` and normalize rewards.

    Caveat: produces offline group-normalized advantage rows from recorded
    trajectories rather than on-policy GRPO rollouts. Groups with fewer than
    ``min_group_size`` rollouts are dropped and tracked separately from
    zero-variance groups.
    """
    if min_group_size < 2:
        raise RlvrPilotError(f"min_group_size must be >= 2, got {min_group_size}")

    grouped: dict[tuple[str, str, str], list[TrajectoryRecord]] = defaultdict(list)
    for rec in records:
        grouped[(rec.problem_id, rec.base_sha, rec.prompt_sha256)].append(rec)

    examples: list[GrpoTrainingExample] = []
    informative_groups = 0
    zero_variance_groups = 0
    undersized_groups_dropped = 0
    dropped_records = 0

    for key in sorted(grouped):
        problem_id, base_sha, prompt_sha = key
        group = sorted(grouped[key], key=lambda r: r.trajectory_id)
        if len(group) < min_group_size:
            undersized_groups_dropped += 1
            dropped_records += len(group)
            continue

        rewards = [rec.reward_scalar for rec in group]
        mean_r = sum(rewards) / len(rewards)
        variance = sum((r - mean_r) ** 2 for r in rewards) / len(rewards)
        std_r = math.sqrt(variance)
        has_signal = std_r > _STD_EPSILON
        if has_signal:
            informative_groups += 1
        else:
            zero_variance_groups += 1

        group_id = canonical_sha256(
            {
                "kind": "swarmlab:grpo-group:v1",
                "problem_id": problem_id,
                "base_sha": base_sha,
                "prompt_sha256": prompt_sha,
            }
        )

        for rec in group:
            if rec.receipt_id is None:
                raise RlvrPilotError(
                    f"trajectory {rec.trajectory_id} is missing required Witness receipt_id"
                )
            advantage = (rec.reward_scalar - mean_r) / std_r if has_signal else 0.0
            examples.append(
                GrpoTrainingExample(
                    group_id=group_id,
                    trajectory_id=rec.trajectory_id,
                    attempt_id=rec.attempt_id,
                    receipt_id=rec.receipt_id,
                    problem_id=rec.problem_id,
                    base_sha=rec.base_sha,
                    prompt_sha256=rec.prompt_sha256,
                    source_model=f"{rec.model.family}/{rec.model.model_name}",
                    verdict=rec.verdict,
                    reward=round(rec.reward_scalar, 8),
                    group_mean_reward=round(mean_r, 8),
                    group_std_reward=round(std_r, 8),
                    advantage=round(advantage, 8),
                    has_learning_signal=has_signal,
                    repair_turns=len(rec.steps),
                    prompt=_format_training_prompt(rec),
                    completion=_format_training_completion(rec),
                )
            )

    return GrpoGroupingResult(
        examples=tuple(examples),
        informative_groups=informative_groups,
        zero_variance_groups=zero_variance_groups,
        undersized_groups_dropped=undersized_groups_dropped,
        dropped_records=dropped_records,
    )


def prepare_grpo_pilot_dataset(
    source_jsonl: Path,
    out_dir: Path,
    *,
    held_out_problem_ids: Sequence[str],
    allowed_train_problem_ids: Sequence[str] | None = None,
    held_out_forbidden_texts: Sequence[tuple[str, str]] = (),
    ledger: LedgerStore | None = None,
    risk1_audit_path: Path | None = None,
    allow_unaudited_input: bool = False,
    config: GrpoLoraConfig | None = None,
    min_group_size: int = 2,
    require_informative_group: bool = True,
) -> tuple[GrpoDatasetManifest, Path, Path]:
    """Validate trajectories, enforce Risk 1 provenance, compute GRPO advantages, and write manifest."""
    records, source_sha = load_verified_rlvr_trajectories(
        source_jsonl,
        held_out_problem_ids=held_out_problem_ids,
        allowed_train_problem_ids=allowed_train_problem_ids,
        held_out_forbidden_texts=held_out_forbidden_texts,
        ledger=ledger,
    )

    if risk1_audit_path is not None:
        attestation, audit_sha = load_and_verify_risk1_audit(
            risk1_audit_path,
            expected_source_sha256=source_sha,
        )
        if attestation.audited_passes != sum(r.verdict is Verdict.PASS for r in records):
            raise RlvrPilotError("Risk 1 audited_passes does not match input PASS count")
        audit_status: Risk1InputProvenance = "audited"
        recorded_audit_sha: str | None = audit_sha
        recorded_override = False
    elif allow_unaudited_input:
        audit_status = "unaudited_override"
        recorded_audit_sha = None
        recorded_override = True
    else:
        raise RlvrPilotError(
            "refusing unaudited RLVR input: provide --risk1-audit attestation bound to "
            "the input JSONL SHA-256, or pass --allow-unaudited-input explicitly"
        )

    grouped = build_grpo_training_examples(
        records,
        min_group_size=min_group_size,
    )
    if not grouped.examples:
        raise RlvrPilotError(
            f"no trajectory groups met min_group_size={min_group_size}; cannot build GRPO dataset"
        )
    if require_informative_group and grouped.informative_groups == 0:
        raise RlvrPilotError(
            "all GRPO groups have zero reward variance (zero learning signal); refusing to train"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    prepared_path = out_dir / "grpo_train.jsonl"
    lines = [json.dumps(ex.model_dump(mode="json"), sort_keys=True) for ex in grouped.examples]
    prepared_text = "\n".join(lines) + "\n"
    prepared_bytes = prepared_text.encode("utf-8")
    prepared_path.write_bytes(prepared_bytes)
    prepared_sha = _sha256_bytes(prepared_bytes)

    # All manifest statistics are computed consistently over emitted training rows.
    verdict_counts: dict[str, int] = {}
    for ex in grouped.examples:
        verdict_counts[ex.verdict.value] = verdict_counts.get(ex.verdict.value, 0) + 1
    rewards = [ex.reward for ex in grouped.examples]
    train_ids = tuple(sorted({ex.problem_id for ex in grouped.examples}))
    total_groups = (
        grouped.informative_groups
        + grouped.zero_variance_groups
        + grouped.undersized_groups_dropped
    )

    manifest = GrpoDatasetManifest(
        created_at=datetime.now(UTC),
        source_jsonl_sha256=source_sha,
        prepared_jsonl_sha256=prepared_sha,
        risk1_audit_status=audit_status,
        risk1_audit_sha256=recorded_audit_sha,
        allow_unaudited_input=recorded_override,
        ledger_verified=ledger is not None,
        train_problem_ids=train_ids,
        held_out_problem_ids=tuple(sorted(set(held_out_problem_ids))),
        loaded_records=len(records),
        emitted_records=len(grouped.examples),
        dropped_records=grouped.dropped_records,
        total_records=len(grouped.examples),
        total_groups=total_groups,
        informative_groups=grouped.informative_groups,
        zero_variance_groups=grouped.zero_variance_groups,
        undersized_groups_dropped=grouped.undersized_groups_dropped,
        verdict_counts=dict(sorted(verdict_counts.items())),
        mean_reward=round(sum(rewards) / len(rewards), 6),
        min_reward=round(min(rewards), 6),
        max_reward=round(max(rewards), 6),
        config=config if config is not None else GrpoLoraConfig(),
    )
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest, prepared_path, manifest_path


def verify_prepared_dataset(
    manifest_path: Path,
    prepared_jsonl_path: Path,
    *,
    expected_held_out_problem_ids: Sequence[str] | None = None,
    expected_train_problem_ids: Sequence[str] | None = None,
) -> GrpoDatasetManifest:
    """Verify prepared ``grpo_train.jsonl`` against ``manifest.json`` and pack splits fail-closed."""
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise RlvrPilotError(f"invalid manifest file: {manifest_path}")
    if prepared_jsonl_path.is_symlink() or not prepared_jsonl_path.is_file():
        raise RlvrPilotError(f"invalid prepared JSONL file: {prepared_jsonl_path}")

    raw_manifest = _parse_json_object(
        manifest_path.read_text(encoding="utf-8"), context=manifest_path.name
    )
    try:
        manifest = GrpoDatasetManifest.model_validate(raw_manifest)
    except ValidationError as exc:
        raise RlvrPilotError(f"invalid manifest schema: {exc}") from exc

    prepared_bytes = prepared_jsonl_path.read_bytes()
    actual_sha = _sha256_bytes(prepared_bytes)
    if actual_sha != manifest.prepared_jsonl_sha256:
        raise RlvrPilotError(
            f"prepared dataset digest mismatch: manifest={manifest.prepared_jsonl_sha256} "
            f"actual={actual_sha}"
        )

    if expected_held_out_problem_ids is not None:
        expected_held = tuple(sorted(set(expected_held_out_problem_ids)))
        if manifest.held_out_problem_ids != expected_held:
            raise RlvrPilotError(
                "manifest held_out_problem_ids disagree with canonical pack split: "
                f"manifest={manifest.held_out_problem_ids} expected={expected_held}"
            )
    if expected_train_problem_ids is not None:
        expected_train_set = set(expected_train_problem_ids)
        bad_train = sorted(set(manifest.train_problem_ids) - expected_train_set)
        if bad_train:
            raise RlvrPilotError(
                f"manifest train_problem_ids contain ids outside canonical train split: {bad_train}"
            )

    train_set = set(manifest.train_problem_ids)
    held_out_set = set(manifest.held_out_problem_ids)
    row_count = 0
    seen_problems: set[str] = set()
    try:
        text = prepared_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise RlvrPilotError(f"prepared dataset is not valid UTF-8: {exc}") from exc

    for lineno, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        raw_row = _parse_json_object(line, context=f"{prepared_jsonl_path.name}:{lineno}")
        try:
            example = GrpoTrainingExample.model_validate(raw_row)
        except ValidationError as exc:
            raise RlvrPilotError(f"invalid GrpoTrainingExample at line {lineno}: {exc}") from exc
        if example.problem_id in held_out_set:
            raise RlvrPilotError(
                f"prepared dataset row {lineno} leaks held_out problem_id={example.problem_id!r}"
            )
        if example.problem_id not in train_set:
            raise RlvrPilotError(
                f"prepared dataset row {lineno} references problem_id={example.problem_id!r} "
                "not declared in manifest.train_problem_ids"
            )
        seen_problems.add(example.problem_id)
        row_count += 1

    if row_count != manifest.emitted_records:
        raise RlvrPilotError(
            f"prepared dataset row count ({row_count}) disagrees with manifest.emitted_records "
            f"({manifest.emitted_records})"
        )
    if seen_problems != train_set:
        raise RlvrPilotError(
            "manifest train_problem_ids do not match problem_ids present in prepared dataset"
        )
    return manifest


class HeldOutTaskResult(BaseModel):
    """Single held-out task evaluation outcome produced by Witness."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    task_id: str = Field(min_length=1)
    problem_id: str = Field(min_length=1)
    attempt_id: str = Field(min_length=64, max_length=64)
    receipt_id: str = Field(min_length=64, max_length=64)
    verdict: Verdict
    metric_value: float | None = None
    security_acceptance: bool
    evidence_level: int = Field(ge=0, le=4)
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    cost_usd: float = Field(default=0.0, ge=0.0)

    @model_validator(mode="after")
    def _check_finite_cost(self) -> HeldOutTaskResult:
        if not math.isfinite(self.cost_usd):
            raise ValueError("cost_usd must be finite")
        if self.metric_value is not None and not math.isfinite(self.metric_value):
            raise ValueError("metric_value must be finite when set")
        return self


class PilotEvalSummary(BaseModel):
    """Aggregated held-out evaluation summary for one model (pre- or post-training)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model_label: str = Field(min_length=1)
    task_results: tuple[HeldOutTaskResult, ...] = Field(min_length=1)
    ledger_replay_ok: bool

    @property
    def task_ids(self) -> tuple[str, ...]:
        return tuple(sorted(item.task_id for item in self.task_results))

    @property
    def task_count(self) -> int:
        return len(self.task_results)

    @property
    def pass_at_1_count(self) -> int:
        return sum(1 for item in self.task_results if item.verdict is Verdict.PASS)

    @property
    def pass_at_1_rate(self) -> float:
        return self.pass_at_1_count / self.task_count

    @property
    def vacuous_rejected_count(self) -> int:
        return sum(1 for item in self.task_results if item.verdict is Verdict.REJECTED_VACUOUS)

    @property
    def hostile_rejected_count(self) -> int:
        return sum(1 for item in self.task_results if item.verdict is Verdict.REJECTED_HOSTILE)

    @property
    def error_count(self) -> int:
        return sum(
            1 for item in self.task_results if item.verdict in (Verdict.ERROR, Verdict.TIMEOUT)
        )

    @property
    def total_cost_usd(self) -> float:
        return round(sum(item.cost_usd for item in self.task_results), 6)

    @property
    def security_accepted_count(self) -> int:
        return sum(1 for item in self.task_results if item.security_acceptance)

    @property
    def security_acceptance_all(self) -> bool:
        return all(item.security_acceptance for item in self.task_results)

    @property
    def min_evidence_level(self) -> int:
        return min(item.evidence_level for item in self.task_results)

    @model_validator(mode="after")
    def _check_unique_tasks(self) -> PilotEvalSummary:
        ids = [item.task_id for item in self.task_results]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate task_id in PilotEvalSummary.task_results")
        return self


class PilotComparisonReport(BaseModel):
    """Claim 1B pre- vs. post-training comparison report with Risk 3 kill-criterion verdict."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    created_at: datetime
    dataset_sha256: str = Field(min_length=64, max_length=64)
    eval_mode: EvalMode
    verifier_kind: VerifierKind
    held_out_complete: bool
    expected_held_out_count: int = Field(ge=1)
    train_problem_ids: tuple[str, ...]
    held_out_problem_ids: tuple[str, ...]
    pre_eval: PilotEvalSummary
    post_eval: PilotEvalSummary
    pre_pass_at_1_rate: float
    post_pass_at_1_rate: float
    pass_at_1_lift_pp: float
    kill_threshold_pp: float = Field(gt=0.0)
    gpu_cost_usd: float = Field(ge=0.0)
    frontier_equivalent_cost_usd: float | None = Field(default=None, ge=0.0)
    status: Claim1BStatus
    decision_reasons: tuple[str, ...] = Field(min_length=1)
    newly_solved_task_ids: tuple[str, ...]
    regressed_task_ids: tuple[str, ...]


def evaluate_claim_1b_pilot(
    pre: PilotEvalSummary,
    post: PilotEvalSummary,
    *,
    dataset_sha256: str,
    train_problem_ids: Sequence[str],
    expected_held_out_problem_ids: Sequence[str],
    eval_mode: EvalMode = "live",
    verifier_kind: VerifierKind = "dafny_cli",
    kill_threshold_pp: float = DEFAULT_KILL_THRESHOLD_PP,
    gpu_cost_usd: float = 0.0,
    frontier_equivalent_cost_usd: float | None = None,
) -> PilotComparisonReport:
    """Compare pre- vs. post-training held-out Witness receipts against Claim 1B & Risk 3."""
    if not _HEX64_RE.fullmatch(dataset_sha256):
        raise RlvrPilotError(f"dataset_sha256 must be a 64-char hex digest, got {dataset_sha256!r}")
    if not math.isfinite(kill_threshold_pp) or kill_threshold_pp <= 0.0:
        raise RlvrPilotError(f"kill_threshold_pp must be finite and > 0, got {kill_threshold_pp!r}")
    if not math.isfinite(gpu_cost_usd) or gpu_cost_usd < 0.0:
        raise RlvrPilotError(f"gpu_cost_usd must be finite and >= 0, got {gpu_cost_usd!r}")
    if frontier_equivalent_cost_usd is not None and (
        not math.isfinite(frontier_equivalent_cost_usd) or frontier_equivalent_cost_usd < 0.0
    ):
        raise RlvrPilotError(
            f"frontier_equivalent_cost_usd must be finite and >= 0, got {frontier_equivalent_cost_usd!r}"
        )

    expected_held_out_set = set(expected_held_out_problem_ids)
    if not expected_held_out_set:
        raise RlvrPilotError("expected_held_out_problem_ids must be non-empty")

    if pre.task_ids != post.task_ids:
        raise RlvrPilotError(
            "pre and post evaluations must cover the exact same frozen held-out task_ids: "
            f"pre={pre.task_ids} post={post.task_ids}"
        )
    pre_problem_ids = tuple(sorted(item.problem_id for item in pre.task_results))
    post_problem_ids = tuple(sorted(item.problem_id for item in post.task_results))
    if pre_problem_ids != post_problem_ids:
        raise RlvrPilotError("pre and post evaluations disagree on held-out problem_ids")

    unexpected_ids = sorted(set(pre_problem_ids) - expected_held_out_set)
    if unexpected_ids:
        raise RlvrPilotError(
            f"evaluated problem_ids are outside manifest held_out split: {unexpected_ids}"
        )

    overlap = sorted(set(train_problem_ids) & set(pre_problem_ids))
    if overlap:
        raise RlvrPilotError(f"held-out evaluation overlaps train_problem_ids (leakage): {overlap}")

    held_out_complete = set(pre_problem_ids) == expected_held_out_set

    pre_by_task = {item.task_id: item for item in pre.task_results}
    post_by_task = {item.task_id: item for item in post.task_results}
    newly_solved = tuple(
        sorted(
            tid
            for tid in pre.task_ids
            if pre_by_task[tid].verdict is not Verdict.PASS
            and post_by_task[tid].verdict is Verdict.PASS
        )
    )
    regressed = tuple(
        sorted(
            tid
            for tid in pre.task_ids
            if pre_by_task[tid].verdict is Verdict.PASS
            and post_by_task[tid].verdict is not Verdict.PASS
        )
    )

    pre_rate = pre.pass_at_1_rate
    post_rate = post.pass_at_1_rate
    lift_pp = round((post_rate - pre_rate) * 100.0, 4)

    kill_reasons: list[str] = []
    if not (pre.ledger_replay_ok and post.ledger_replay_ok):
        kill_reasons.append("ledger replay invariant check failed on pre or post evaluation")
    if lift_pp < kill_threshold_pp:
        kill_reasons.append(
            f"verified pass@1 lift ({lift_pp:+.2f} pp) is below the Risk 3 threshold "
            f"(+{kill_threshold_pp:.2f} pp)"
        )
    if frontier_equivalent_cost_usd is not None and gpu_cost_usd > frontier_equivalent_cost_usd:
        kill_reasons.append(
            f"training GPU cost (${gpu_cost_usd:.4f}) exceeds frontier equivalent inference "
            f"cost (${frontier_equivalent_cost_usd:.4f})"
        )

    non_evidentiary_reasons: list[str] = []
    if eval_mode != "live":
        non_evidentiary_reasons.append(
            f"eval_mode={eval_mode!r} is non-evidentiary and cannot produce CLAIM_1B_SUPPORTED"
        )
    if verifier_kind == "demo_string_compare":
        non_evidentiary_reasons.append(
            "verifier_kind='demo_string_compare' is non-evidentiary (real Witness verifier required)"
        )
    if eval_mode == "live" and verifier_kind == "custom_command":
        non_evidentiary_reasons.append(
            "--verifier-cmd overrides the frozen Dafny verifier; this run is non-evidentiary"
        )
    if not held_out_complete:
        non_evidentiary_reasons.append(
            f"partial held-out evaluation ({len(pre_problem_ids)}/{len(expected_held_out_set)} "
            "tasks) cannot produce CLAIM_1B_SUPPORTED"
        )

    advisory_notes: list[str] = []
    if frontier_equivalent_cost_usd is None:
        advisory_notes.append(
            "Risk 3 cost bound not evaluated (frontier_equivalent_cost_usd not provided)"
        )
    if not (pre.security_acceptance_all and post.security_acceptance_all):
        advisory_notes.append(
            "unsandboxed Witness receipts present "
            f"(security_acceptance={pre.security_accepted_count}/{pre.task_count} pre, "
            f"{post.security_accepted_count}/{post.task_count} post; "
            f"min evidence_level={pre.min_evidence_level}/{post.min_evidence_level})"
        )

    if kill_reasons:
        status: Claim1BStatus = "CLAIM_1B_FALSIFIED_KILL_CRITERION"
        reasons = kill_reasons + non_evidentiary_reasons + advisory_notes
    elif non_evidentiary_reasons:
        status = "CLAIM_1B_NON_EVIDENTIARY"
        reasons = [
            f"observed pass@1 lift was {lift_pp:+.2f} pp (>= +{kill_threshold_pp:.2f} pp), "
            "but evaluation is non-evidentiary",
            *non_evidentiary_reasons,
            *advisory_notes,
        ]
    else:
        status = "CLAIM_1B_SUPPORTED"
        reasons = [
            f"verified pass@1 improved by {lift_pp:+.2f} pp (>= +{kill_threshold_pp:.2f} pp) "
            f"across all {pre.task_count} held-out tasks in live mode with clean Witness ledger replay",
            *advisory_notes,
        ]

    return PilotComparisonReport(
        created_at=datetime.now(UTC),
        dataset_sha256=dataset_sha256,
        eval_mode=eval_mode,
        verifier_kind=verifier_kind,
        held_out_complete=held_out_complete,
        expected_held_out_count=len(expected_held_out_set),
        train_problem_ids=tuple(sorted(set(train_problem_ids))),
        held_out_problem_ids=pre_problem_ids,
        pre_eval=pre,
        post_eval=post,
        pre_pass_at_1_rate=round(pre_rate, 6),
        post_pass_at_1_rate=round(post_rate, 6),
        pass_at_1_lift_pp=lift_pp,
        kill_threshold_pp=kill_threshold_pp,
        gpu_cost_usd=round(gpu_cost_usd, 6),
        frontier_equivalent_cost_usd=(
            round(frontier_equivalent_cost_usd, 6)
            if frontier_equivalent_cost_usd is not None
            else None
        ),
        status=status,
        decision_reasons=tuple(reasons),
        newly_solved_task_ids=newly_solved,
        regressed_task_ids=regressed,
    )


def render_pilot_report_markdown(report: PilotComparisonReport) -> str:
    """Render an honest explain-the-number Markdown report for Claim 1B."""
    cost_line = (
        f"${report.frontier_equivalent_cost_usd:.4f}"
        if report.frontier_equivalent_cost_usd is not None
        else "not evaluated (not provided)"
    )
    lines = [
        "# Claim 1B RLVR / GRPO Pilot Report",
        "",
        f"- **Decision:** `{report.status}`",
        f"- **Evaluation mode:** `{report.eval_mode}`",
        f"- **Verifier kind:** `{report.verifier_kind}`",
        f"- **Held-out coverage:** {len(report.held_out_problem_ids)}/{report.expected_held_out_count} "
        f"(complete: `{report.held_out_complete}`)",
        f"- **Prepared dataset SHA-256:** `{report.dataset_sha256}`",
        f"- **Train problems:** {len(report.train_problem_ids)} (disjoint from held-out)",
        f"- **Pre-training model (`{report.pre_eval.model_label}`):** "
        f"{report.pre_eval.pass_at_1_count}/{report.pre_eval.task_count} "
        f"({report.pre_pass_at_1_rate * 100.0:.2f}%)",
        f"- **Post-training model (`{report.post_eval.model_label}`):** "
        f"{report.post_eval.pass_at_1_count}/{report.post_eval.task_count} "
        f"({report.post_pass_at_1_rate * 100.0:.2f}%)",
        f"- **Verified pass@1 lift:** `{report.pass_at_1_lift_pp:+.2f} pp` "
        f"(Risk 3 threshold: `+{report.kill_threshold_pp:.2f} pp`)",
        f"- **Vacuous rejections (pre / post):** "
        f"{report.pre_eval.vacuous_rejected_count} / {report.post_eval.vacuous_rejected_count}",
        f"- **Hostile rejections (pre / post):** "
        f"{report.pre_eval.hostile_rejected_count} / {report.post_eval.hostile_rejected_count}",
        f"- **Ledger replay invariants OK (pre / post):** "
        f"{report.pre_eval.ledger_replay_ok} / {report.post_eval.ledger_replay_ok}",
        f"- **Security acceptance (pre / post):** "
        f"{report.pre_eval.security_accepted_count}/{report.pre_eval.task_count} "
        f"(all={report.pre_eval.security_acceptance_all}) / "
        f"{report.post_eval.security_accepted_count}/{report.post_eval.task_count} "
        f"(all={report.post_eval.security_acceptance_all})",
        f"- **Min evidence level (pre / post):** "
        f"{report.pre_eval.min_evidence_level} / {report.post_eval.min_evidence_level}",
        f"- **GPU training cost:** `${report.gpu_cost_usd:.4f}`",
        f"- **Frontier equivalent inference cost:** {cost_line}",
        "",
        "## Decision Reasons",
    ]
    for reason in report.decision_reasons:
        lines.append(f"- {reason}")
    lines.append("")
    lines.append("## Task Transitions")
    lines.append(
        "- **Newly solved:** "
        + (", ".join(report.newly_solved_task_ids) if report.newly_solved_task_ids else "none")
    )
    lines.append(
        "- **Regressed:** "
        + (", ".join(report.regressed_task_ids) if report.regressed_task_ids else "none")
    )
    return "\n".join(lines) + "\n"
