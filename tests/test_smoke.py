"""Smoke tests for frozen Layer-0 contracts and CLI entrypoint."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from swarmlab.cli import main
from swarmlab.contracts import (
    EvidenceLevel,
    SandboxKind,
    Verdict,
    VerificationReceipt,
)


def _sha(char: str) -> str:
    return char * 64


def test_cli_doctor() -> None:
    assert main(["doctor"]) == 0


def test_receipt_rejects_fake_security_acceptance() -> None:
    with pytest.raises(ValidationError, match="security_acceptance"):
        VerificationReceipt(
            receipt_id=_sha("a"),
            attempt_id=_sha("b"),
            problem_id="flashprove-q24",
            verdict=Verdict.PASS,
            metric_value=1.0,
            evidence_level=EvidenceLevel.VERIFIED_ORACLE,
            sandbox_kind=SandboxKind.DOCKER,
            security_acceptance=True,
            stdout_sha256=_sha("c"),
            stderr_sha256=_sha("d"),
            duration_seconds=0.5,
            environment_digest=_sha("e"),
            replayed_from_base_sha="3439e485",
            verified_at=datetime.now(UTC),
        )


def test_receipt_local_process_requires_reason() -> None:
    with pytest.raises(ValidationError, match="allow_unsandboxed_reason"):
        VerificationReceipt(
            receipt_id=_sha("a"),
            attempt_id=_sha("b"),
            problem_id="flashprove-q24",
            verdict=Verdict.PASS,
            metric_value=1.0,
            sandbox_kind=SandboxKind.LOCAL_PROCESS,
            security_acceptance=False,
            allow_unsandboxed_reason=None,
            stdout_sha256=_sha("c"),
            stderr_sha256=_sha("d"),
            duration_seconds=0.5,
            environment_digest=_sha("e"),
            replayed_from_base_sha="3439e485",
            verified_at=datetime.now(UTC),
        )
