"""Test-side Witness signer, built from the same contract helpers as the worker daemon."""

from __future__ import annotations

import hashlib
import shlex
import uuid
from collections.abc import Sequence
from typing import Any

from swarmlab.cluster import ed25519
from swarmlab.contracts import (
    Attempt,
    ProblemSpec,
    Verdict,
    VerificationReceipt,
    compute_receipt_id,
)
from swarmlab.contracts.models import (
    HostileAttestation,
    hostile_set_digest,
    signed_outcome_for,
    witness_envelope_signing_payload,
    witness_receipt_signing_payload,
)
from swarmlab.contracts.witness_output import observe_verifier_output

WITNESS_KEY = ed25519.keypair_from_seed(b"\x07" * 32)


# Real argv for tests that execute a command, independent of the production parser.
FLAG = "--swarmlab-hostile-v1"
REJECT_LINE = "SWARMLAB-HOSTILE-V1 REJECT\n"
ACCEPT_LINE = "SWARMLAB-HOSTILE-V1 ACCEPT\n"


def checker(code: str) -> tuple[str, ...]:
    return ("python3", "-I", "-S", "-B", "-c", code, FLAG)


REJECT = checker(f"print({REJECT_LINE!r}, end=''); raise SystemExit(42)")
ACCEPT = checker(f"print({ACCEPT_LINE!r}, end='')")
REJECT_CMD = shlex.join(REJECT)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def seal(receipt: VerificationReceipt) -> VerificationReceipt:
    return receipt.model_copy(update={"receipt_id": compute_receipt_id(receipt)})


def sign_receipt(
    receipt: VerificationReceipt,
    problem: ProblemSpec,
    attempt: Attempt,
    *,
    key: ed25519.Ed25519KeyPair = WITNESS_KEY,
    nonce: str | None = None,
    run_id: str | None = None,
    hostile: Sequence[str] = ("false",),
    legacy: bool = False,
    mutant_stdout: str = REJECT_LINE,
    mutant_stderr: str = "",
) -> VerificationReceipt:
    """Bind and sign ``receipt`` the way an honest Witness and coordinator would."""
    outcome = signed_outcome_for(receipt.verdict)
    assert outcome is not None
    nonce, run_id = nonce or uuid.uuid4().hex, run_id or uuid.uuid4().hex
    commands = [_sha(command) for command in hostile]
    hostile_set = hostile_set_digest(commands) if commands else None
    shared: dict[str, Any] = {
        "daemon_id": receipt.daemon_id or "d" * 32,
        "base_sha": receipt.replayed_from_base_sha,
        "patch_sha256": _sha(attempt.patch_diff),
        "environment_digest": receipt.environment_digest,
        "security_acceptance": receipt.security_acceptance,
        "problem_id": problem.problem_id,
        "hostile_set_sha256": hostile_set,
    }
    command_sha = _sha(shlex.join(problem.verifier.command))
    signature = key.sign(
        witness_receipt_signing_payload(
            run_id=run_id,
            request_nonce=nonce,
            command_sha256=command_sha,
            stdout_sha256=receipt.stdout_sha256,
            stderr_sha256=receipt.stderr_sha256,
            witness_outcome=outcome,
            metric_value=receipt.metric_value,
            metrics=receipt.metrics,
            timing_samples_s=receipt.timing_samples_s,
            warmup_samples_s=receipt.warmup_samples_s,
            **shared,
        )
    )
    mutants: list[HostileAttestation] = []
    for index, command in enumerate(commands if receipt.verdict is Verdict.PASS else ()):
        fields: dict[str, Any] = {
            "command_sha256": command,
            "run_id": f"{run_id}-hostile-{index}",
            "request_nonce": uuid.uuid4().hex,
            "stdout_sha256": _sha(mutant_stdout),
            "stderr_sha256": _sha(mutant_stderr),
        }
        payload = witness_receipt_signing_payload(
            witness_outcome="fail" if legacy else "hostile_rejected_v1",
            hostile_parent_nonce=nonce,
            **fields,
            **shared,
        )
        mutants.append(HostileAttestation(signature_hex=key.sign(payload).hex(), **fields))
    return seal(
        receipt.model_copy(
            update={
                "daemon_id": shared["daemon_id"],
                "patch_sha256": shared["patch_sha256"],
                "command_sha256": command_sha,
                "run_id": run_id,
                "request_nonce": nonce,
                "hostile_set_sha256": hostile_set,
                "hostile_attestations": tuple(mutants) or None,
                "signature_hex": signature.hex(),
                "signer_pubkey_hex": key.public_key_hex,
            }
        )
    )


def sign_reply(
    request: dict[str, Any],
    envelope: dict[str, Any],
    key: ed25519.Ed25519KeyPair = WITNESS_KEY,
) -> None:
    """Add the ``/v1/verify`` signature fields to a fake worker's wire reply."""
    run: dict[str, Any] = envelope["runner_receipt"]
    observed = observe_verifier_output(
        run["stdout"],
        exit_code=run["exit_code"],
        timed_out=run["timed_out"],
        command=request["verify_cmd"],
        problem_id=request.get("problem_id"),
        metric_key=request.get("metric_key"),
        parse_mode=request.get("parse_mode"),
        hostile=request.get("hostile_parent_nonce") is not None,
        stderr=run["stderr"],
        firecracker_rc=run["firecracker_rc"],
        hostile_set_sha256=request.get("hostile_set_sha256"),
    )
    shared: dict[str, Any] = {
        "daemon_id": envelope["daemon_id"],
        "run_id": run["run_id"],
        "request_nonce": request["request_nonce"],
        "base_sha": envelope["base_sha"],
        "patch_sha256": envelope["patch_sha256"],
        "environment_digest": envelope["environment_digest"],
        "stdout_sha256": _sha(run["stdout"]),
        "stderr_sha256": _sha(run["stderr"]),
        "security_acceptance": envelope["security_acceptance"],
        "problem_id": request.get("problem_id"),
        "metric_value": observed.metric_value,
    }
    receipt_payload = witness_receipt_signing_payload(
        command_sha256=envelope["verify_cmd_sha256"],
        witness_outcome=observed.outcome,
        metrics=observed.metrics,
        timing_samples_s=observed.timing_samples_s,
        warmup_samples_s=observed.warmup_samples_s,
        hostile_set_sha256=request.get("hostile_set_sha256"),
        hostile_parent_nonce=request.get("hostile_parent_nonce"),
        **shared,
    )
    envelope_payload = witness_envelope_signing_payload(
        node=envelope["node"],
        verify_cmd_sha256=envelope["verify_cmd_sha256"],
        exit_code=run["exit_code"],
        timed_out=run["timed_out"],
        network_mode=run["network_mode"],
        rootfs_read_only=run["rootfs_read_only"],
        guest_uid=run["guest_uid"],
        network_interfaces=run["network_interfaces"],
        firecracker_rc=run["firecracker_rc"],
        receipt_payload_sha256=hashlib.sha256(receipt_payload).hexdigest(),
        mirror_tree_sha256=envelope.get("mirror_tree_sha256"),
        **shared,
    )
    envelope.update(
        request_nonce=request["request_nonce"],
        problem_id=request.get("problem_id"),
        signed_metric_value=observed.metric_value,
        signer_pubkey_hex=key.public_key_hex,
        signature_hex=key.sign(receipt_payload).hex(),
        envelope_signature_hex=key.sign(envelope_payload).hex(),
    )


# The outer process is a test stand-in for a declared checker that fails before
# reporting its verdict. Exercise the actual shell and interpreter failure modes.
CHECKER_FAILURES = (
    "no-such-checker value.txt",
    "./",
    "kill -9 $$",
    "kill -SEGV $$",
    "python3 no_such_check.py",
    "python3 -c 'import no_such_module'",
    "timeout 0.1 sleep 5",
    "false",
    "true",
    "exit 42",
    "echo 'SWARMLAB-HOSTILE-V1 REJECT'; exit 1",
    "echo 'SWARMLAB-HOSTILE-V1 REJECT'; echo warning >&2; exit 42",
)


def broken_checker(script: str) -> tuple[str, ...]:
    return checker(f"import os; os.execlp('bash', 'bash', '-c', {script!r})")
