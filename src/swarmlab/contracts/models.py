"""Frozen Layer-0 data contracts for SwarmLab.

All higher layers depend on these models. This module MUST remain pure:
no subprocesses, no network I/O, and no filesystem writes.
"""

from __future__ import annotations

import hashlib
import hmac
import ipaddress
import json
import math
import re
from collections.abc import Collection, Mapping
from datetime import datetime
from enum import IntEnum, StrEnum
from functools import lru_cache
from typing import Annotated, Literal, cast

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    field_validator,
    model_serializer,
    model_validator,
)

# ---------------------------------------------------------------------------
# Pure-Python RFC 8032 Ed25519 verification & canonical Witness signing
# ---------------------------------------------------------------------------
# Kept at Layer 0 (pure stdlib only) so contracts and harness can verify
# Witness signatures without importing Layer-2 cluster modules.

_ED_P = (1 << 255) - 19
_ED_L = (1 << 252) + 27742317777372353535851937790883648493
_ED_D = (-121665 * pow(121666, _ED_P - 2, _ED_P)) % _ED_P
_ED_I = pow(2, (_ED_P - 1) // 4, _ED_P)
_EdPoint = tuple[int, int, int, int]


def _ed_recover_x(y: int, sign: int) -> int | None:
    if y >= _ED_P:
        return None
    y2 = (y * y) % _ED_P
    u = (y2 - 1) % _ED_P
    v = (_ED_D * y2 + 1) % _ED_P
    v3 = (v * v * v) % _ED_P
    v7 = (v3 * v3 * v) % _ED_P
    x = (u * v3 * pow((u * v7) % _ED_P, (_ED_P - 5) // 8, _ED_P)) % _ED_P
    check = (v * x * x) % _ED_P
    if check == u:
        pass
    elif check == (-u) % _ED_P:
        x = (x * _ED_I) % _ED_P
    else:
        return None
    if x == 0 and sign == 1:
        return None
    if (x & 1) != sign:
        x = _ED_P - x
    return x


def _ed_make_base_point() -> _EdPoint:
    by = (4 * pow(5, _ED_P - 2, _ED_P)) % _ED_P
    bx = _ed_recover_x(by, 0)
    assert bx is not None
    return (bx, by, 1, (bx * by) % _ED_P)


_ED_IDENTITY: _EdPoint = (0, 1, 1, 0)
_ED_IDENTITY_BYTES: bytes = (1).to_bytes(32, "little")
_ED_BASE_POINT: _EdPoint = _ed_make_base_point()


def _ed_point_add(p1: _EdPoint, p2: _EdPoint) -> _EdPoint:
    x1, y1, z1, t1 = p1
    x2, y2, z2, t2 = p2
    a = ((y1 - x1) * (y2 - x2)) % _ED_P
    b = ((y1 + x1) * (y2 + x2)) % _ED_P
    c = (2 * _ED_D * t1 * t2) % _ED_P
    d = (2 * z1 * z2) % _ED_P
    e = (b - a) % _ED_P
    f = (d - c) % _ED_P
    g = (d + c) % _ED_P
    h = (b + a) % _ED_P
    return ((e * f) % _ED_P, (g * h) % _ED_P, (f * g) % _ED_P, (e * h) % _ED_P)


def _ed_point_double(p: _EdPoint) -> _EdPoint:
    x1, y1, z1, _ = p
    a = (x1 * x1) % _ED_P
    b = (y1 * y1) % _ED_P
    c = (2 * z1 * z1) % _ED_P
    h = (a + b) % _ED_P
    e = (h - pow(x1 + y1, 2, _ED_P)) % _ED_P
    g = (a - b) % _ED_P
    f = (c + g) % _ED_P
    return ((e * f) % _ED_P, (g * h) % _ED_P, (f * g) % _ED_P, (e * h) % _ED_P)


def _ed_point_mul(scalar: int, point: _EdPoint) -> _EdPoint:
    result = _ED_IDENTITY
    addend = point
    k = scalar
    while k > 0:
        if k & 1:
            result = _ed_point_add(result, addend)
        addend = _ed_point_double(addend)
        k >>= 1
    return result


def _ed_point_encode(point: _EdPoint) -> bytes:
    x, y, z, _ = point
    z_inv = pow(z, _ED_P - 2, _ED_P)
    ax = (x * z_inv) % _ED_P
    ay = (y * z_inv) % _ED_P
    return (ay | ((ax & 1) << 255)).to_bytes(32, "little")


def _ed_point_decode(data: bytes) -> _EdPoint | None:
    if len(data) != 32:
        return None
    raw = int.from_bytes(data, "little")
    y = raw & ((1 << 255) - 1)
    sign = (raw >> 255) & 1
    x = _ed_recover_x(y, sign)
    if x is None:
        return None
    return (x, y, 1, (x * y) % _ED_P)


def _ed_is_low_order(point: _EdPoint) -> bool:
    return hmac.compare_digest(_ed_point_encode(_ed_point_mul(8, point)), _ED_IDENTITY_BYTES)


# Pure, and about 5 ms each: every frontier replay checks the same stored receipts again.
@lru_cache(maxsize=8192)
def verify_ed25519_signature(public_key: bytes, message: bytes, signature: bytes) -> bool:
    """Verify an RFC 8032 Ed25519 signature fail-closed with canonical & torsion checks."""
    if len(public_key) != 32 or len(signature) != 64:
        return False
    a_point = _ed_point_decode(public_key)
    if a_point is None or _ed_is_low_order(a_point):
        return False
    r_bytes = signature[:32]
    r_point = _ed_point_decode(r_bytes)
    if r_point is None or _ed_is_low_order(r_point):
        return False
    s = int.from_bytes(signature[32:], "little")
    if s >= _ED_L:
        return False
    k = int.from_bytes(hashlib.sha512(r_bytes + public_key + message).digest(), "little") % _ED_L
    lhs = _ed_point_encode(_ed_point_mul(s, _ED_BASE_POINT))
    rhs = _ed_point_encode(_ed_point_add(r_point, _ed_point_mul(k, a_point)))
    return hmac.compare_digest(lhs, rhs)


WITNESS_RECEIPT_SIGNATURE_DOMAIN = "swarmlab:witness-receipt:v1"
WITNESS_ENVELOPE_SIGNATURE_DOMAIN = "swarmlab:witness-envelope:v1"
_HEX64_PATTERN = re.compile(r"^[0-9a-f]{64}$", re.ASCII)
_HEX128_PATTERN = re.compile(r"^[0-9a-f]{128}$", re.ASCII)
_RECEIPT_EXTENSION_FIELDS = frozenset(
    (
        "patch_sha256",
        "command_sha256",
        "daemon_id",
        "run_id",
        "request_nonce",
        "signature_hex",
        "signer_pubkey_hex",
        "timing_samples_s",
        "warmup_samples_s",
        "hostile_set_sha256",
        "hostile_attestations",
    )
)

# What the Witness itself observed. ``fail`` covers a nonzero exit and unusable output.
type WitnessOutcome = Literal["pass", "fail", "timeout", "hostile_rejected_v1"]
HOSTILE_REJECTION = "SWARMLAB-HOSTILE-V1 REJECT\n"
_REJECTION_SHA = hashlib.sha256(HOSTILE_REJECTION.encode()).hexdigest()
_EMPTY_SHA = hashlib.sha256(b"").hexdigest()


def _normalize_signing_value(value: object) -> object:
    if value is None or isinstance(value, bool | str):
        return value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("non-finite float in signing payload")
        return 0.0 if value == 0.0 else float(value)
    if isinstance(value, list | tuple):
        seq = cast("list[object] | tuple[object, ...]", value)
        return [_normalize_signing_value(item) for item in seq]
    if isinstance(value, Mapping):
        mapping = cast("Mapping[object, object]", value)
        out: dict[str, object] = {}
        for k, v in mapping.items():
            if not isinstance(k, str):
                raise ValueError("signing payload keys must be strings")
            out[k] = _normalize_signing_value(v)
        return out
    raise ValueError(f"unsupported value in signing payload: {type(value).__name__}")


def _canonical_signing_bytes(domain: str, payload: Mapping[str, object]) -> bytes:
    normalized = _normalize_signing_value(payload)
    body = json.dumps(
        normalized,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return domain.encode("utf-8") + b"\0" + body


def _signing_float(value: object) -> float:
    """Coerce a metric so ``1`` and ``1.0`` sign identically. Booleans are not numbers."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError("signed metric must be a number")
    try:
        return float(value)
    except OverflowError as exc:
        raise ValueError("signed metric is out of range") from exc


def _signing_samples(samples: Collection[float] | None) -> list[float] | None:
    return None if samples is None else [_signing_float(item) for item in samples]


def hostile_set_digest(command_sha256s: Collection[str]) -> str:
    """Digest of the ordered hostile-mutant command digests planned for one replay."""
    return hashlib.sha256(
        _canonical_signing_bytes(
            "swarmlab:witness-hostile-set:v1", {"commands": list(command_sha256s)}
        )
    ).hexdigest()


def witness_receipt_signing_payload(
    *,
    daemon_id: str,
    run_id: str,
    request_nonce: str,
    base_sha: str | None,
    patch_sha256: str,
    command_sha256: str,
    environment_digest: str,
    stdout_sha256: str,
    stderr_sha256: str,
    security_acceptance: bool,
    witness_outcome: WitnessOutcome,
    problem_id: str | None = None,
    metric_value: float | None = None,
    metrics: Mapping[str, float] | None = None,
    timing_samples_s: Collection[float] | None = None,
    warmup_samples_s: Collection[float] | None = None,
    hostile_set_sha256: str | None = None,
    hostile_parent_nonce: str | None = None,
) -> bytes:
    """Canonical domain-separated bytes signed by the Witness for receipt verification.

    ``hostile_set_sha256`` commits the primary replay to its hostile mutants before any
    of them run. ``hostile_parent_nonce`` is set only on a mutant replay and ties it to
    that primary, so a mutant result can never be used for another receipt.
    """
    return _canonical_signing_bytes(
        WITNESS_RECEIPT_SIGNATURE_DOMAIN,
        {
            "base_sha": base_sha,
            "command_sha256": command_sha256,
            "daemon_id": daemon_id,
            "environment_digest": environment_digest,
            "hostile_parent_nonce": hostile_parent_nonce,
            "hostile_set_sha256": hostile_set_sha256,
            "metric_value": None if metric_value is None else _signing_float(metric_value),
            "metrics": {k: _signing_float(v) for k, v in (metrics or {}).items()},
            "patch_sha256": patch_sha256,
            "problem_id": problem_id,
            "request_nonce": request_nonce,
            "run_id": run_id,
            "security_acceptance": bool(security_acceptance),
            "stderr_sha256": stderr_sha256,
            "stdout_sha256": stdout_sha256,
            "timing_samples_s": _signing_samples(timing_samples_s),
            "warmup_samples_s": _signing_samples(warmup_samples_s),
            "witness_outcome": witness_outcome,
        },
    )


def witness_envelope_signing_payload(
    *,
    node: str,
    daemon_id: str,
    run_id: str,
    request_nonce: str,
    base_sha: str | None,
    patch_sha256: str,
    verify_cmd_sha256: str,
    environment_digest: str,
    stdout_sha256: str,
    stderr_sha256: str,
    exit_code: int,
    timed_out: bool,
    network_mode: str,
    rootfs_read_only: bool,
    guest_uid: int,
    network_interfaces: int,
    firecracker_rc: int,
    security_acceptance: bool,
    receipt_payload_sha256: str,
    mirror_tree_sha256: str | None = None,
    problem_id: str | None = None,
    metric_value: float | None = None,
) -> bytes:
    """Canonical domain-separated bytes signed by the Witness for ``/v1/verify`` wire replies.

    ``receipt_payload_sha256`` binds every field of the receipt payload to this envelope.
    """
    return _canonical_signing_bytes(
        WITNESS_ENVELOPE_SIGNATURE_DOMAIN,
        {
            "base_sha": base_sha,
            "daemon_id": daemon_id,
            "environment_digest": environment_digest,
            "exit_code": exit_code,
            "firecracker_rc": firecracker_rc,
            "guest_uid": guest_uid,
            "metric_value": None if metric_value is None else _signing_float(metric_value),
            "mirror_tree_sha256": mirror_tree_sha256,
            "network_interfaces": network_interfaces,
            "network_mode": network_mode,
            "node": node,
            "patch_sha256": patch_sha256,
            "problem_id": problem_id,
            "receipt_payload_sha256": receipt_payload_sha256,
            "request_nonce": request_nonce,
            "rootfs_read_only": bool(rootfs_read_only),
            "run_id": run_id,
            "security_acceptance": bool(security_acceptance),
            "stderr_sha256": stderr_sha256,
            "stdout_sha256": stdout_sha256,
            "timed_out": bool(timed_out),
            "verify_cmd_sha256": verify_cmd_sha256,
        },
    )


def _median_samples(samples: tuple[float, ...]) -> float:
    ordered = sorted(samples)
    mid = len(ordered) // 2
    if len(ordered) % 2 == 1:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2.0


def normalize_host_name(host: str) -> str:
    """One spelling per host name or IP literal. Never resolves names."""
    name = host.strip().rstrip(".").lower()
    literal = name[1:-1] if name.startswith("[") and name.endswith("]") else name
    try:
        address = ipaddress.ip_address(literal)
    except ValueError:
        return name
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped is not None:
        address = address.ipv4_mapped
    return str(address)


def pubkey_is_trusted(
    signer_pubkey_hex: str,
    trusted_pubkeys: Collection[str] | Mapping[str, str],
    *,
    daemon_id: str | None = None,
    node: str | None = None,
) -> bool:
    """Fail-closed check that ``signer_pubkey_hex`` matches the pinned trusted key registry.

    With a mapping, every claimed identity that has a pin must match it. A valid pin
    for ``daemon_id`` never excuses a mismatch on ``node``, or the other way round.
    """
    if not _HEX64_PATTERN.fullmatch(signer_pubkey_hex):
        return False
    if not trusted_pubkeys:
        return False
    if isinstance(trusted_pubkeys, Mapping):
        mapping = cast(Mapping[str, str], trusted_pubkeys)
        lowered: dict[str, str] = {}
        for raw_name, raw_key in mapping.items():
            key = raw_key.strip().lower()
            if lowered.setdefault(normalize_host_name(raw_name), key) != key:
                return False  # Two spellings of one identity disagree.
        claimed = [normalize_host_name(name) for name in (node, daemon_id) if name is not None]
        pins = [lowered[name] for name in claimed if name in lowered]
        if pins:
            return all(
                _HEX64_PATTERN.fullmatch(pin) is not None
                and hmac.compare_digest(signer_pubkey_hex, pin)
                for pin in pins
            )
        if node is not None:
            return False
        return any(
            _HEX64_PATTERN.fullmatch(val) is not None
            and hmac.compare_digest(signer_pubkey_hex, val)
            for val in lowered.values()
        )
    return any(
        _HEX64_PATTERN.fullmatch(key.strip().lower()) is not None
        and hmac.compare_digest(signer_pubkey_hex, key.strip().lower())
        for key in trusted_pubkeys
    )


_OUTCOME_BY_VERDICT: dict[str, WitnessOutcome] = {
    "pass": "pass",
    "fail": "fail",
    "rejected_vacuous": "fail",
    "timeout": "timeout",
}


def signed_outcome_for(verdict: Verdict) -> WitnessOutcome | None:
    """The Witness outcome a signed receipt with ``verdict`` must carry, if any can."""
    return _OUTCOME_BY_VERDICT.get(verdict.value)


def _hostile_proof_valid(receipt: VerificationReceipt, public_key: bytes) -> bool:
    """Check that the Witness signed a rejection of every mutant the primary committed to."""
    mutants = receipt.hostile_attestations
    if (
        not mutants
        or receipt.verdict is not Verdict.PASS
        or receipt.hostile_set_sha256 is None
        or receipt.daemon_id is None
        or receipt.patch_sha256 is None
        or not hmac.compare_digest(
            hostile_set_digest([m.command_sha256 for m in mutants]), receipt.hostile_set_sha256
        )
        or len({receipt.request_nonce, *(m.request_nonce for m in mutants)}) != len(mutants) + 1
        or len({receipt.run_id, *(m.run_id for m in mutants)}) != len(mutants) + 1
    ):
        return False
    return all(
        m.stdout_sha256 == _REJECTION_SHA
        and m.stderr_sha256 == _EMPTY_SHA
        and verify_ed25519_signature(
            public_key,
            witness_receipt_signing_payload(
                daemon_id=receipt.daemon_id,
                run_id=m.run_id,
                request_nonce=m.request_nonce,
                base_sha=receipt.replayed_from_base_sha,
                patch_sha256=receipt.patch_sha256,
                command_sha256=m.command_sha256,
                environment_digest=receipt.environment_digest,
                stdout_sha256=m.stdout_sha256,
                stderr_sha256=m.stderr_sha256,
                security_acceptance=receipt.security_acceptance,
                witness_outcome="hostile_rejected_v1",
                problem_id=receipt.problem_id,
                hostile_set_sha256=receipt.hostile_set_sha256,
                hostile_parent_nonce=receipt.request_nonce,
            ),
            bytes.fromhex(m.signature_hex),
        )
        for m in mutants
    )


def receipt_evidence_supported(
    receipt: VerificationReceipt,
    *,
    trusted_pubkeys: Collection[str] | Mapping[str, str] | None = None,
    require_signed: bool = False,
    allow_unpinned_pubkeys: bool = False,
) -> bool:
    """Validate claimed support without rewriting historical labels or content IDs.

    An unsigned development receipt has no portable hostile proof. Never treat a
    partial signature or committed suite as an unsigned development receipt.
    """
    if (
        not require_signed
        and trusted_pubkeys is None
        and receipt.signature_hex is None
        and receipt.signer_pubkey_hex is None
        and receipt.hostile_set_sha256 is None
        and receipt.hostile_attestations is None
    ):
        return receipt.evidence_level <= EvidenceLevel.LIMITED
    return verify_receipt_signature(
        receipt,
        trusted_pubkeys=trusted_pubkeys,
        require_signed=require_signed,
        allow_unpinned_pubkeys=allow_unpinned_pubkeys,
    )


def verify_receipt_signature(
    receipt: VerificationReceipt,
    *,
    trusted_pubkeys: Collection[str] | Mapping[str, str] | None = None,
    expected_patch_sha256: str | None = None,
    expected_command_sha256: str | None = None,
    require_signed: bool = False,
    allow_unpinned_pubkeys: bool = False,
) -> bool:
    """Verify the Witness Ed25519 signature and direct bindings on ``receipt`` fail-closed.

    Without ``trusted_pubkeys`` this only shows the receipt is unmodified since *some* key
    signed it. ``require_signed`` therefore needs pinned keys, unless a development run
    passes ``allow_unpinned_pubkeys``. Evidence above ``LIMITED`` also needs a signed
    rejection of every hostile mutant.
    """
    if require_signed and trusted_pubkeys is None and not allow_unpinned_pubkeys:
        return False
    outcome = signed_outcome_for(receipt.verdict)
    if outcome is None or (
        outcome != "pass" and receipt.evidence_level is not EvidenceLevel.UNTESTED
    ):
        return False
    if (
        not receipt.daemon_id
        or not receipt.run_id
        or not receipt.request_nonce
        or not receipt.patch_sha256
        or not receipt.command_sha256
        or not receipt.signer_pubkey_hex
        or not receipt.signature_hex
    ):
        return False
    if not (
        _HEX64_PATTERN.fullmatch(receipt.patch_sha256)
        and _HEX64_PATTERN.fullmatch(receipt.command_sha256)
        and _HEX64_PATTERN.fullmatch(receipt.signer_pubkey_hex)
        and _HEX128_PATTERN.fullmatch(receipt.signature_hex)
    ):
        return False
    if expected_patch_sha256 is not None and not hmac.compare_digest(
        receipt.patch_sha256, expected_patch_sha256
    ):
        return False
    if expected_command_sha256 is not None and not hmac.compare_digest(
        receipt.command_sha256, expected_command_sha256
    ):
        return False
    if trusted_pubkeys is not None and not pubkey_is_trusted(
        receipt.signer_pubkey_hex, trusted_pubkeys, daemon_id=receipt.daemon_id
    ):
        return False
    try:
        payload = witness_receipt_signing_payload(
            daemon_id=receipt.daemon_id,
            run_id=receipt.run_id,
            request_nonce=receipt.request_nonce,
            base_sha=receipt.replayed_from_base_sha,
            patch_sha256=receipt.patch_sha256,
            command_sha256=receipt.command_sha256,
            environment_digest=receipt.environment_digest,
            stdout_sha256=receipt.stdout_sha256,
            stderr_sha256=receipt.stderr_sha256,
            security_acceptance=receipt.security_acceptance,
            witness_outcome=outcome,
            problem_id=receipt.problem_id,
            metric_value=receipt.metric_value,
            metrics=receipt.metrics,
            timing_samples_s=receipt.timing_samples_s,
            warmup_samples_s=receipt.warmup_samples_s,
            hostile_set_sha256=receipt.hostile_set_sha256,
        )
        public_key = bytes.fromhex(receipt.signer_pubkey_hex)
        if not verify_ed25519_signature(public_key, payload, bytes.fromhex(receipt.signature_hex)):
            return False
        if receipt.evidence_level > EvidenceLevel.LIMITED and not receipt.security_acceptance:
            return False
        needs_proof = (
            receipt.evidence_level > EvidenceLevel.LIMITED
            or receipt.hostile_attestations is not None
            # The Witness was told mutants would follow, so a PASS must show their results.
            or (outcome == "pass" and receipt.hostile_set_sha256 is not None)
        )
        return not needs_proof or _hostile_proof_valid(receipt, public_key)
    except ValueError:
        return False


class MetricDirection(StrEnum):
    """Optimization direction for a problem's primary metric."""

    MINIMIZE = "minimize"
    MAXIMIZE = "maximize"


class SandboxKind(StrEnum):
    """Execution isolation backend recorded on every receipt."""

    OPENSWARM_FIRECRACKER = "openswarm_firecracker"
    DOCKER = "docker"
    BWRAP = "bwrap"
    LOCAL_PROCESS = "local_process"


# Stable failure_reason values shared by the Witness and remote agent.
SCAN_TIMEOUT = "source check deadline exceeded"
SCAN_FAILED = "source check worker failed"


class Verdict(StrEnum):
    """Deterministic outcome emitted by the independent Witness."""

    PASS = "pass"
    FAIL = "fail"
    ERROR = "error"
    TIMEOUT = "timeout"
    REJECTED_HOSTILE = "rejected_hostile"
    # Surface B/C anti-vacuity rejection: the verifier accepted, but the proof
    # obligations do not bind to the spec or hostile mutants were admitted.
    REJECTED_VACUOUS = "rejected_vacuous"


class EvidenceLevel(IntEnum):
    """0-4 evidence scoring rubric adapted from Swarm Dynamics Lab + oracle verification."""

    UNTESTED = 0
    EXPLORATORY = 1
    LIMITED = 2
    REPLICATED = 3
    VERIFIED_ORACLE = 4


class TaskStatus(StrEnum):
    """Lifecycle status for a git-native research board task."""

    OPEN = "open"
    CLAIMED = "claimed"
    COMPLETED = "completed"
    BLOCKED = "blocked"


class VerifierSpec(BaseModel):
    """Frozen mechanical verifier definition for a research problem."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    command: tuple[str, ...] = Field(min_length=1)
    timeout_seconds: int = Field(default=300, ge=1, le=86400)
    metric_key: str = Field(min_length=1)
    direction: MetricDirection
    parse_mode: Literal["json_stdout", "exit_code"] = "json_stdout"


class ProblemSpec(BaseModel):
    """Immutable specification of an open research problem and its boundaries."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    problem_id: str = Field(min_length=1, pattern=r"^[a-z0-9][a-z0-9._-]{0,127}$")
    title: str = Field(min_length=1)
    description: str = Field(min_length=1)
    repo_url: str = Field(min_length=1)
    base_sha: str = Field(min_length=7, max_length=64)
    allowed_paths: tuple[str, ...] = Field(default_factory=tuple)
    frozen_paths: tuple[str, ...] = Field(default_factory=tuple)
    verifier: VerifierSpec
    baseline_metric: float | None = None
    tags: tuple[str, ...] = Field(default_factory=tuple)


class ModelInfo(BaseModel):
    """Provider-agnostic metadata describing the solver model or human contributor."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    family: str = Field(min_length=1)
    model_name: str = Field(min_length=1)
    inference_mode: Literal["api", "local_gpu", "external_cli", "human", "unknown"] = "unknown"


class Attempt(BaseModel):
    """Content-addressed candidate research submission against a ProblemSpec."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    attempt_id: str = Field(min_length=16, max_length=128)
    problem_id: str = Field(min_length=1)
    parent_attempt_id: str | None = None
    base_sha: str = Field(min_length=7, max_length=64)
    contributor_id: str = Field(min_length=1, max_length=128)
    model: ModelInfo
    hypothesis: str = Field(min_length=1)
    patch_diff: str
    changed_paths: tuple[str, ...] = Field(default_factory=tuple)
    created_at: datetime
    metadata: dict[str, str] = Field(default_factory=dict)


class HostTelemetry(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    schema_version: Literal[1] = 1
    pmu_available: bool = Field(default=False, strict=True)
    pmu_unavailable_reason: str | None = None
    pmu_scope: Literal["guest_only", "all", "none"] = "none"
    pmu_vcpu_threads: int = Field(default=0, ge=0, strict=True)
    pmu_multiplexed: bool = Field(default=False, strict=True)
    pmu_min_coverage: float | None = Field(default=None, ge=0, le=1, strict=True)
    instructions: int | None = Field(default=None, ge=0, strict=True)
    cycles: int | None = Field(default=None, ge=0, strict=True)
    l1i_read_misses: int | None = Field(default=None, ge=0, strict=True)
    llc_read_misses: int | None = Field(default=None, ge=0, strict=True)
    branch_instructions: int | None = Field(default=None, ge=0, strict=True)
    branch_misses: int | None = Field(default=None, ge=0, strict=True)
    ipc: float | None = Field(default=None, ge=0, strict=True)
    l1i_mpki: float | None = Field(default=None, ge=0, strict=True)
    llc_mpki: float | None = Field(default=None, ge=0, strict=True)
    branch_miss_rate: float | None = Field(default=None, ge=0, le=1, strict=True)
    cgroup_available: bool = Field(default=False, strict=True)
    cpu_usage_usec: int | None = Field(default=None, ge=0, strict=True)
    cpu_user_usec: int | None = Field(default=None, ge=0, strict=True)
    cpu_system_usec: int | None = Field(default=None, ge=0, strict=True)
    cpu_nr_throttled: int | None = Field(default=None, ge=0, strict=True)
    cpu_throttled_usec: int | None = Field(default=None, ge=0, strict=True)
    memory_peak_bytes: int | None = Field(default=None, ge=0, strict=True)
    memory_oom_events: int | None = Field(default=None, ge=0, strict=True)
    memory_oom_kill_events: int | None = Field(default=None, ge=0, strict=True)
    io_read_bytes: int | None = Field(default=None, ge=0, strict=True)
    io_write_bytes: int | None = Field(default=None, ge=0, strict=True)
    psi_cpu_some_usec: int | None = Field(default=None, ge=0, strict=True)
    psi_mem_some_usec: int | None = Field(default=None, ge=0, strict=True)
    psi_io_some_usec: int | None = Field(default=None, ge=0, strict=True)
    anomalies: tuple[str, ...] = ()

    @field_validator("schema_version", mode="before")
    @classmethod
    def _version(cls, value: object) -> int:
        if type(value) is not int:
            raise ValueError("expected integer version")
        return value


class HostileAttestation(BaseModel):
    """Witness-signed rejection of one hostile mutant, bound to its primary replay.

    The daemon, patch, base, environment and signer are those of the enclosing receipt.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    command_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    run_id: str = Field(min_length=1, max_length=128)
    request_nonce: str = Field(min_length=16, max_length=128)
    stdout_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    stderr_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    signature_hex: str = Field(pattern=r"^[0-9a-f]{128}$")


class VerificationReceipt(BaseModel):
    """Tamper-evident receipt emitted exclusively by the independent Witness."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    receipt_id: str = Field(min_length=16, max_length=128)
    attempt_id: str = Field(min_length=16, max_length=128)
    problem_id: str = Field(min_length=1)
    verdict: Verdict
    metadata: dict[
        Literal["messages_sha256", "trajectory_sha256"],
        Annotated[str, Field(pattern="^[a-f0-9]{64}$")],
    ] = Field(default_factory=lambda: {})
    metric_value: float | None = None
    metrics: dict[str, float] = Field(default_factory=dict)
    evidence_level: EvidenceLevel = EvidenceLevel.UNTESTED
    sandbox_kind: SandboxKind
    security_acceptance: bool
    allow_unsandboxed_reason: str | None = None
    stdout_sha256: str = Field(min_length=64, max_length=64)
    stderr_sha256: str = Field(min_length=64, max_length=64)
    duration_seconds: float = Field(ge=0.0)
    host_telemetry: HostTelemetry | None = None
    environment_digest: str = Field(min_length=16, max_length=128)
    replayed_from_base_sha: str = Field(min_length=7, max_length=64)
    verified_at: datetime
    failure_reason: str | None = None
    # Direct execution bindings and Witness Ed25519 attestation (P1-2 / P2-5).
    patch_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    command_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    daemon_id: str | None = Field(default=None, min_length=1, max_length=128)
    run_id: str | None = Field(default=None, min_length=1, max_length=128)
    request_nonce: str | None = Field(default=None, min_length=16, max_length=128)
    signature_hex: str | None = Field(default=None, pattern=r"^[0-9a-f]{128}$")
    signer_pubkey_hex: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    # Ordered raw benchmark timing samples and warmup samples (P2-8).
    timing_samples_s: tuple[float, ...] | None = None
    warmup_samples_s: tuple[float, ...] | None = None
    # The mutants the signed primary replay committed to, and their signed rejections.
    hostile_set_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    hostile_attestations: tuple[HostileAttestation, ...] | None = None

    @field_validator("timing_samples_s", "warmup_samples_s", mode="before")
    @classmethod
    def _validate_sample_sequence(cls, value: object) -> tuple[float, ...] | None:
        if value is None:
            return None
        if not isinstance(value, list | tuple):
            raise ValueError("timing samples must be a list or tuple of positive finite floats")
        seq = cast("list[object] | tuple[object, ...]", value)
        out: list[float] = []
        for item in seq:
            if isinstance(item, bool) or not isinstance(item, int | float):
                raise ValueError("timing sample must be a finite positive number")
            fval = float(item)
            if not math.isfinite(fval) or fval <= 0.0:
                raise ValueError("timing sample must be a finite positive number")
            out.append(fval)
        return tuple(out)

    @model_validator(mode="after")
    def _enforce_trust_invariants(self) -> VerificationReceipt:
        if self.security_acceptance and self.sandbox_kind is not SandboxKind.OPENSWARM_FIRECRACKER:
            raise ValueError(
                "security_acceptance=True is only permitted for openswarm_firecracker sandboxes"
            )
        if self.sandbox_kind is SandboxKind.LOCAL_PROCESS and not (
            self.allow_unsandboxed_reason and self.allow_unsandboxed_reason.strip()
        ):
            raise ValueError("local_process sandbox requires a non-empty allow_unsandboxed_reason")
        if self.verdict is Verdict.PASS and self.metric_value is None:
            raise ValueError("verdict=pass requires a numeric metric_value")
        if (self.signature_hex is not None) != (self.signer_pubkey_hex is not None):
            raise ValueError("signature_hex and signer_pubkey_hex must both be set or both omitted")
        if self.signature_hex is not None and not all(
            (
                self.patch_sha256,
                self.command_sha256,
                self.daemon_id,
                self.run_id,
                self.request_nonce,
            )
        ):
            raise ValueError(
                "signed VerificationReceipt requires patch_sha256, command_sha256, "
                "daemon_id, run_id, and request_nonce"
            )
        if self.timing_samples_s is not None:
            if len(self.timing_samples_s) < 1:
                raise ValueError("timing_samples_s must be non-empty when present")
            if "verify_wall_s" in self.metrics and not math.isclose(
                self.metrics["verify_wall_s"],
                _median_samples(self.timing_samples_s),
                rel_tol=1e-9,
                abs_tol=1e-12,
            ):
                raise ValueError("timing_samples_s median disagrees with verify_wall_s")
            if "verify_wall_min_s" in self.metrics and not math.isclose(
                self.metrics["verify_wall_min_s"],
                min(self.timing_samples_s),
                rel_tol=1e-9,
                abs_tol=1e-12,
            ):
                raise ValueError("timing_samples_s min disagrees with verify_wall_min_s")
            if "verify_wall_max_s" in self.metrics and not math.isclose(
                self.metrics["verify_wall_max_s"],
                max(self.timing_samples_s),
                rel_tol=1e-9,
                abs_tol=1e-12,
            ):
                raise ValueError("timing_samples_s max disagrees with verify_wall_max_s")
        return self

    @model_serializer(mode="wrap")
    def _omit_absent_extensions(self, handler: SerializerFunctionWrapHandler) -> dict[str, object]:
        # Keep v1 ledger bytes and content IDs unchanged when additive binding,
        # signature, and raw timing sample fields are absent (None).
        data: dict[str, object] = handler(self)
        if not self.metadata:
            data.pop("metadata", None)
        for key in _RECEIPT_EXTENSION_FIELDS:
            if data.get(key) is None:
                data.pop(key, None)
        return data


class ToolStep(BaseModel):
    """One recorded tool interaction inside a worker rollout trajectory."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    step_index: int = Field(ge=0)
    tool_name: str = Field(min_length=1)
    input_summary: str
    output_summary: str
    exit_code: int | None = None
    duration_ms: int = Field(default=0, ge=0)

    reasoning_content: str | None = None

    @model_serializer(mode="wrap")
    def _omit_absent_reasoning(self, handler: SerializerFunctionWrapHandler) -> dict[str, object]:
        # The v1 ledger hashes the Python dump, including explicit nulls for
        # older fields. Do not globally exclude_none or change legacy bytes.
        data: dict[str, object] = handler(self)
        if not self.reasoning_content or not self.reasoning_content.strip():
            data.pop("reasoning_content", None)
        return data


class TrajectoryRecord(BaseModel):
    """Standardized, secret-scrubbed rollout record for RLVR/GRPO and LoRA training."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    trajectory_id: str = Field(min_length=16, max_length=128)
    attempt_id: str = Field(min_length=16, max_length=128)
    problem_id: str = Field(min_length=1)
    base_sha: str = Field(min_length=7, max_length=64)
    prompt_sha256: str = Field(min_length=64, max_length=64)
    receipt_id: str | None = Field(default=None, min_length=16, max_length=128)
    model: ModelInfo
    steps: tuple[ToolStep, ...] = Field(default_factory=tuple)
    patch_diff: str
    verdict: Verdict
    metric_value: float | None = None
    marginal_delta: float = 0.0
    reward_scalar: float = 0.0
    scrubbed: bool = True
    recorded_at: datetime


class ContributorCredit(BaseModel):
    """Anti-Sybil marginal frontier credit accumulated by one contributor."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    contributor_id: str = Field(min_length=1)
    total_attempts: int = Field(ge=0)
    passed_attempts: int = Field(ge=0)
    frontier_advances: int = Field(ge=0)
    total_marginal_delta: float = Field(ge=0.0)


class FrontierEntry(BaseModel):
    """Single verified frontier advancement in chronological order."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    attempt_id: str = Field(min_length=16, max_length=128)
    receipt_id: str = Field(min_length=16, max_length=128)
    contributor_id: str = Field(min_length=1)
    metric_value: float
    marginal_delta: float = Field(gt=0.0)
    evidence_level: EvidenceLevel
    verified_at: datetime


class FrontierSnapshot(BaseModel):
    """Deterministically derived frontier state and contributor leaderboard."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    problem_id: str = Field(min_length=1)
    direction: MetricDirection
    baseline_metric: float | None = None
    best_metric: float | None = None
    best_attempt_id: str | None = None
    total_attempts: int = Field(ge=0)
    passed_attempts: int = Field(ge=0)
    frontier_history: tuple[FrontierEntry, ...] = Field(default_factory=tuple)
    credits: tuple[ContributorCredit, ...] = Field(default_factory=tuple)


class BoardTask(BaseModel):
    """Git-native task item for human and AI agent coordination."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    task_id: str = Field(min_length=1, pattern=r"^[a-z0-9][a-z0-9._-]{0,127}$")
    problem_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    description: str = Field(min_length=1)
    status: TaskStatus = TaskStatus.OPEN
    claimed_by: str | None = None
    depends_on: tuple[str, ...] = Field(default_factory=tuple)
    tags: tuple[str, ...] = Field(default_factory=tuple)
    created_at: datetime
    updated_at: datetime
