"""Second, public Witness signature. Never redact or publish the private envelope.

Pins are trusted configuration, not receipt fields. A live caller must supply a
fresh expected nonce and consume it once; archival verification is stateless.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from datetime import datetime
from typing import Annotated, Final, Literal, Self, cast

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from swarmlab.contracts import ed25519
from swarmlab.contracts.mission_control import ExhibitSignatureCheck, assert_public_safe

PUBLIC_RECEIPT_SCHEMA_V1: Final = "swarmlab.public_receipt.v1"
PUBLIC_RECEIPT_DOMAIN: Final = b"swarmlab.public_receipt.v1\n"
MAX_PUBLIC_RECEIPT_BYTES: Final = 4096

type Digest = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
type KeyId = Annotated[str, Field(pattern=r"^[a-z0-9][a-z0-9_-]{2,63}$")]


class _Record(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        strict=True,
        serialize_by_alias=True,
        hide_input_in_errors=True,
        revalidate_instances="always",
    )

    @model_validator(mode="before")
    @classmethod
    def _known_fields(cls, data: object) -> object:
        # Extra-field locations otherwise echo attacker-controlled keys.
        if isinstance(data, Mapping):
            allowed = {f.alias or name for name, f in cls.model_fields.items()}
            if not allowed.issuperset(cast(Mapping[object, object], data)):
                raise ValueError("unexpected public receipt field")
            return cast(Mapping[object, object], data)
        return data


class PublicWitnessPayload(_Record):
    schema_id: Literal["swarmlab.public_receipt.v1"] = Field(alias="schema")
    key_id: KeyId
    node_alias: str = Field(pattern=r"^node-(?:0[1-9]|[1-9][0-9])$")
    attempt_public_id: str = Field(pattern=r"^[a-f0-9]{12,64}$")
    fact_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")
    base_sha: str = Field(pattern=r"^[a-f0-9]{40}(?:[a-f0-9]{24})?$")
    patch_sha256: Digest
    verify_cmd_sha256: Digest
    outcome: Literal["pass", "fail"]
    sealed_sandbox: bool
    dvr_manifest_sha256: Digest | None
    issued_at: str = Field(
        pattern=r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]{1,6})?Z$"
    )
    request_nonce: str = Field(pattern=r"^[A-Za-z0-9_-]{1,128}$")

    @field_validator("issued_at")
    @classmethod
    def _timestamp(cls, value: str) -> str:
        try:
            datetime.fromisoformat(value)
        except ValueError:
            raise ValueError("invalid UTC timestamp") from None
        return value

    @model_validator(mode="after")
    def _safe(self) -> Self:
        if self.outcome == "pass" and not self.sealed_sandbox:
            raise ValueError("pass requires a sealed sandbox")
        if any(
            re.search(r"(?i)daemon|localhost", v)
            for v in (self.key_id, self.fact_id, self.request_nonce)
        ):
            raise ValueError("private identifier")
        assert_public_safe(self)
        return self


class PublicWitnessReceipt(PublicWitnessPayload):
    signature_hex: str = Field(pattern=r"^[a-f0-9]{128}$")


class PinnedPublicKey(_Record):
    key_id: KeyId
    public_key_hex: Digest
    status: Literal["active", "revoked"]
    node_alias: Annotated[str, Field(pattern=r"^node-(?:0[1-9]|[1-9][0-9])$")] | None = None

    @field_validator("public_key_hex")
    @classmethod
    def _valid_encoding(cls, value: str) -> str:
        # Share the exact canonical point checks of the existing verifier.
        point = ed25519._point_decode(bytes.fromhex(value))  # pyright: ignore[reportPrivateUsage]
        if point is None or ed25519._is_low_order(point):  # pyright: ignore[reportPrivateUsage]
            raise ValueError("invalid Ed25519 pin")
        return value


class PinnedKeyring(_Record):
    keys: tuple[PinnedPublicKey, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique(self) -> Self:
        if len({k.key_id for k in self.keys}) != len(self.keys) or len(
            {k.public_key_hex for k in self.keys}
        ) != len(self.keys):
            raise ValueError("duplicate pin")
        aliases = [
            k.node_alias for k in self.keys if k.status == "active" and k.node_alias is not None
        ]
        if len(set(aliases)) != len(aliases):
            raise ValueError("duplicate active signer alias")
        return self

    def resolve(self, key_id: str) -> PinnedPublicKey:
        for pin in self.keys:
            if pin.key_id == key_id and pin.status == "active":
                return pin
        raise ValueError("unknown or revoked pin")


def _canonical(fields: Mapping[str, object]) -> bytes:
    return json.dumps(
        fields, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode("utf-8")


def public_receipt_signing_bytes(payload: PublicWitnessPayload) -> bytes:
    """All wire values are ASCII strings, booleans or null, with no nested keys."""
    return PUBLIC_RECEIPT_DOMAIN + _canonical(
        payload.model_dump(by_alias=True, exclude={"signature_hex"})
    )


def _wire_fields(payload: PublicWitnessPayload) -> dict[str, object]:
    # model_copy(update=...) skips validation and model_dump silently drops extras.
    fields = dict(vars(payload))
    if fields.keys() != type(payload).model_fields.keys():
        raise ValueError("invalid receipt fields")
    fields["schema"] = fields.pop("schema_id")
    return fields


def _validate[T: PublicWitnessPayload](model: type[T], data: object) -> T:
    try:
        return model.model_validate(data)
    except ValueError:
        # Even with hide_input_in_errors, ValidationError.errors() retains inputs.
        pass
    raise ValueError("invalid or unsafe public receipt")


def canonical_public_receipt_bytes(receipt: PublicWitnessReceipt) -> bytes:
    checked = _validate(PublicWitnessReceipt, _wire_fields(receipt))
    return _canonical(checked.model_dump(by_alias=True))


def sign_public_witness_receipt(
    payload: PublicWitnessPayload | Mapping[str, object], *, seed: bytes, key_id: str
) -> PublicWitnessReceipt:
    fields = _wire_fields(payload) if isinstance(payload, PublicWitnessPayload) else dict(payload)
    if fields.setdefault("key_id", key_id) != key_id:
        raise ValueError("signing key mismatch")
    fields.setdefault("schema", PUBLIC_RECEIPT_SCHEMA_V1)
    body = _validate(PublicWitnessPayload, fields)
    signature = ed25519.sign(seed, public_receipt_signing_bytes(body))
    return _validate(PublicWitnessReceipt, {**fields, "signature_hex": signature.hex()})


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON key")
    return result


def _reject_number(_: str) -> object:
    raise ValueError("unexpected JSON number")


def _parse_json(wire: str | bytes) -> object:
    try:
        raw = wire.encode("utf-8") if isinstance(wire, str) else wire
        if len(raw) <= MAX_PUBLIC_RECEIPT_BYTES:
            return json.loads(
                raw.decode("utf-8"),
                object_pairs_hook=_unique_object,
                parse_constant=_reject_number,
                parse_float=_reject_number,
                parse_int=_reject_number,
            )
        error = "oversized receipt"
    except (ValueError, RecursionError):
        # Raise outside the handler so decoder inputs cannot escape via __context__.
        error = "invalid receipt JSON"
    raise ValueError(error)


def verify_public_witness_receipt(
    receipt_or_bytes: PublicWitnessReceipt | bytes | str | Mapping[str, object],
    keyring: PinnedKeyring,
    *,
    require_pass: bool = False,
    require_sealed: bool = True,
    expected_request_nonce: str | None = None,
) -> ExhibitSignatureCheck:
    """Raise on any rejection. Publisher verification is not a browser check."""
    data: object = receipt_or_bytes
    if isinstance(receipt_or_bytes, (str, bytes)):
        if len(receipt_or_bytes) > MAX_PUBLIC_RECEIPT_BYTES:
            raise ValueError("oversized receipt")
        data = _parse_json(receipt_or_bytes)
    elif isinstance(receipt_or_bytes, PublicWitnessReceipt):
        data = _wire_fields(receipt_or_bytes)
    receipt = _validate(PublicWitnessReceipt, data)
    ring = PinnedKeyring.model_validate(keyring)
    pin = ring.resolve(receipt.key_id)
    if (pin.node_alias is not None and receipt.node_alias != pin.node_alias) or any(
        other.status == "active"
        and other.key_id != pin.key_id
        and other.node_alias == receipt.node_alias
        for other in ring.keys
    ):
        raise ValueError("signer alias mismatch")
    if not ed25519.verify(
        bytes.fromhex(pin.public_key_hex),
        public_receipt_signing_bytes(receipt),
        bytes.fromhex(receipt.signature_hex),
    ):
        raise ValueError("invalid receipt signature")
    if (require_pass and receipt.outcome != "pass") or (
        require_sealed and not receipt.sealed_sandbox
    ):
        raise ValueError("receipt policy not satisfied")
    if expected_request_nonce is not None and receipt.request_nonce != expected_request_nonce:
        raise ValueError("unexpected request nonce")
    return ExhibitSignatureCheck(checked_by="publisher", key_pinned=True, browser_verifiable=True)


def project_from_witness_fields(
    fields: Mapping[str, object],
    *,
    node_alias: str,
    fact_id: str,
    attempt_public_id: str,
    key_id: str,
    dvr_manifest_sha256: str | None = None,
) -> PublicWitnessPayload:
    """Project already authenticated execution facts using publisher-assigned IDs."""
    outcome = fields.get("witness_outcome")
    exit_code = fields.get("exit_code")
    if (
        type(outcome) is not str
        or outcome not in ("pass", "fail")
        or type(exit_code) is not int
        or (outcome == "pass" and exit_code != 0)
        or fields.get("timed_out") is not False
        or fields.get("hostile_parent_nonce") is not None
    ):
        raise ValueError("missing or invalid Witness result")
    if any(attempt_public_id == fields.get(name) for name in ("daemon_id", "node", "run_id")):
        raise ValueError("attempt ID matches private identifier")
    uid = fields.get("guest_uid")
    rc = fields.get("firecracker_rc")
    interfaces = fields.get("network_interfaces")
    if not (
        fields.get("security_acceptance") is True
        and type(rc) is int
        and rc == 0
        and fields.get("network_mode") == "none"
        and fields.get("rootfs_read_only") is True
        and type(uid) is int
        and uid > 0
        and type(interfaces) is int
        and interfaces == 0
    ):
        raise ValueError("missing or unsafe Witness isolation evidence")
    return _validate(
        PublicWitnessPayload,
        {
            "schema": PUBLIC_RECEIPT_SCHEMA_V1,
            "key_id": key_id,
            "node_alias": node_alias,
            "fact_id": fact_id,
            "attempt_public_id": attempt_public_id,
            "dvr_manifest_sha256": dvr_manifest_sha256,
            "sealed_sandbox": True,
            "outcome": outcome,
            **{
                name: fields.get(name)
                for name in (
                    "base_sha",
                    "patch_sha256",
                    "verify_cmd_sha256",
                    "issued_at",
                    "request_nonce",
                )
            },
        },
    )
