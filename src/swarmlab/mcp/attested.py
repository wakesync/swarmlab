"""Attested model evals: a separate table that only signed runner records can enter.

An MCP client can claim to be any model, so nothing it sends reaches this table.
Writing goes through ``AttestedEvalImporter``, a host-side class the MCP server
never constructs. The server's own database connections are also denied write
access to the table (see ``store.py``).
"""

from __future__ import annotations

import base64
import contextlib
import sqlite3
from collections.abc import Iterable
from itertools import islice
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from swarmlab.contracts.ed25519 import Ed25519KeyPair
from swarmlab.mcp.models import McpError
from swarmlab.mcp.receipts import content_id, signature_ok, signing_bytes
from swarmlab.mcp.store import McpStore

ATTESTED_DOMAIN = b"swarmlab:mcp-attested-eval:v1"


class AttestedEval(BaseModel):
    """One model evaluation, signed by the SwarmLab runner that executed it."""

    model_config = ConfigDict(
        frozen=True, extra="forbid", allow_inf_nan=False, strict=True, revalidate_instances="always"
    )

    record_version: Literal[1] = 1
    record_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    model_id: str = Field(min_length=1, max_length=160)
    bounty_id: str = Field(min_length=1, max_length=128)
    metric_value: float
    log_improvement_score: float = Field(ge=0.0)
    evaluated_at_utc: str = Field(min_length=1, max_length=40)
    runner_public_key_hex: str = Field(pattern=r"^[0-9a-f]{64}$")
    signature_b64: str = Field(max_length=88)


def seal_attested_eval(draft: AttestedEval, runner_key: Ed25519KeyPair) -> AttestedEval:
    """Runner side: fill in the ID, public key and signature."""
    draft = AttestedEval.model_validate(draft)
    keyed = draft.model_copy(update={"runner_public_key_hex": runner_key.public_key_hex})
    named = keyed.model_copy(update={"record_id": content_id(ATTESTED_DOMAIN, keyed, "record_id")})
    signature = runner_key.sign(signing_bytes(ATTESTED_DOMAIN, named, "signature_b64"))
    return named.model_copy(update={"signature_b64": base64.b64encode(signature).decode("ascii")})


def attested_ok(record: AttestedEval, runner_keys: frozenset[str]) -> bool:
    try:
        AttestedEval.model_validate(record)
        return (
            record.runner_public_key_hex in runner_keys
            and record.record_id == content_id(ATTESTED_DOMAIN, record, "record_id")
            and signature_ok(
                record.runner_public_key_hex,
                signing_bytes(ATTESTED_DOMAIN, record, "signature_b64"),
                record.signature_b64,
            )
        )
    except (ValueError, UnicodeError):
        return False


class AttestedEvalImporter:
    """Host-only writer. ``runner_keys`` is the operator's allowlist of runner keys."""

    def __init__(self, store: McpStore, runner_keys: Iterable[str]) -> None:
        self._path = store.path
        keys = list(islice(runner_keys, 1025))
        if len(keys) > 1024 or any(len(key) != 64 for key in keys):
            raise ValueError("invalid runner key list")
        self._keys = frozenset(keys)
        if store.receipt_public_key_hex in self._keys:
            raise ValueError("the MCP receipt key cannot also be a runner key")

    def add(self, record: AttestedEval) -> None:
        if not attested_ok(record, self._keys):
            raise McpError("not_attested", "record is not signed by an attested runner key")
        with contextlib.closing(sqlite3.connect(self._path, timeout=5.0)) as conn, conn:
            conn.execute(
                "INSERT OR IGNORE INTO attested_evals (record_id, record_json) VALUES (?, ?)",
                (record.record_id, record.model_dump_json()),
            )
