#!/usr/bin/env python3
"""Typecheck the lifecycle specs and replay seeded simulations and negative controls."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from check_spec_drift import verify

ROOT = Path(__file__).resolve().parents[1]
SPECS = Path("specs/quint")
RLVR = "rlvr_session_lifecycle"
TICKET = "jobticket_lifecycle"
SAMPLES = 2000
STEPS = 40
POOL = "worker_witness_pool"
THIN = "dm_thin_storage"
NET = "v2_network_grants"
FLEET = "fleet_runner_lifecycle"
GW = "gateway_lease_lifecycle"
HIBERNATION = "vm_hibernation_lifecycle"
WITNESS = "witness_attempt"
EXECUTION = "sandbox_execution"
FIXED = {
    "relay_lineage": (
        (
            "inv_seed_trusted_promoted",
            "inv_seed_digest_matches",
            "inv_handoff_no_prose",
            "inv_parent_matches_seed",
            "inv_cumulative_base",
            "inv_ledger_monotone",
            "inv_frontier_monotone",
            "inv_stop_is_final",
        ),
        (
            "promoted",
            "rejectedQuorum",
            "notesRead",
            "stopRecorded",
            "redrawRefused",
            "interruptedRetryWon",
        ),
    ),
    GW: (
        ("inv_pin", "inv_fence", "inv_once", "inv_bound", "inv_stop"),
        ("reassigned", "draining", "drained", "both"),
    ),
    THIN: (
        (
            "inv_single_guest_binding",
            "inv_never_delete_mounted_or_referenced",
            "inv_watermark_fail_closed",
            "inv_no_live_id_recycle",
            "inv_refcount_consistent",
        ),
        (
            "snapshotActive",
            "teardownQuarantined",
            "quarantineCleared",
            "watermarkRejected",
            "restartReconciled",
        ),
    ),
    NET: (
        (
            "inv_quarantine_enforced",
            "inv_fail_closed_rule_install",
            "inv_unique_grant_binding",
            "inv_no_egress_without_live_grant",
            "inv_generation_monotonic",
        ),
        (
            "slotActive",
            "installFailedClosed",
            "quarantineHeldAcrossRestart",
            "quarantineExpiredFreed",
            "revokedDeniesEgress",
            "crossSlotDuplicateRejected",
            "reusedSlot",
        ),
    ),
    FLEET: (
        (
            "inv_at_most_once_publish",
            "inv_no_publish_after_cancel",
            "inv_batch_all_or_nothing",
            "inv_evidence_held_until_settled",
            "inv_strict_jail_precedence",
            "inv_no_double_reader_close",
            "inv_stopped_clean",
            "inv_reader_accounted",
        ),
        (
            "normalDrain",
            "graceful",
            "forced",
            "overrideStop",
            "startupCleanup",
            "commitUnknown",
            "stoppedAfterCommit",
            "infraReported",
            "endedUnpublished",
        ),
    ),
    POOL: (
        (
            "inv_disjoint_pins",
            "inv_quarantined_never_allocated",
            "inv_pin_conservation",
            "inv_no_double_release",
            "inv_pinned_requires_single_vcpu",
            "inv_capacity_bounds",
        ),
        (
            "dirtyQuarantined",
            "quarantinedCleared",
            "partialCreateQuarantined",
            "concurrentTwoSlots",
        ),
    ),
    RLVR: (
        (
            "inv_no_slot_deadlock",
            "inv_no_stranded_session_on_shutdown",
            "inv_no_lock_order_inversion",
            "inv_shutdown_drained",
            "inv_capacity_bounds",
        ),
        ("scored", "closeDuringScore", "stopDuringCreate", "stopped"),
    ),
    TICKET: (
        (
            "inv_commit_before_launch",
            "inv_at_most_one_launch",
            "inv_no_release_after_commit",
            "inv_single_settlement",
            "inv_capacity_accounting",
            "inv_deadlines",
            "inv_launch_authority",
            "inv_receipt_identity",
        ),
        (
            "afterExpiry",
            "recovered",
            "redelivered",
            "timedOut",
            "crashedWithVM",
            "staleLaunchRejected",
            "staleReceiptRejected",
            "redeliveredAfterRestart",
            "crashedDuringClosing",
        ),
    ),
    HIBERNATION: (
        (
            "inv_unique_runnable_owner",
            "inv_no_stale_thaw",
            "inv_bounded_tokens_and_debt",
            "inv_no_unpinned_dependency",
            "inv_matched_disk_mem_epoch",
            "inv_terminal_monotonic",
            "inv_no_witness_sleep",
        ),
        (
            "hibernatedRam",
            "demotedNvme",
            "thawedActive",
            "wakeCoalesced",
            "enospcHandled",
            "quarantinedDebt",
            "witnessRanWhileSleeping",
            "deleteRaced",
            "demoteFenced",
            "readmittedThawing",
            "captureRetriedAfterAbort",
            "concurrentOps",
            "thawFencedDeleteOrExpiry",
            "nvmeRetryPreserved",
        ),
    ),
    WITNESS: (
        (
            "inv_order",
            "inv_verdict",
            "inv_patch_bound",
            "inv_pass_complete",
            "inv_mutant_conclusive",
            "inv_evidence",
        ),
        (
            "oraclePass",
            "unchallengedPass",
            "weakPass",
            "mutantAccepted",
            "mutantCut",
            "mutantWeaker",
            "mutantRaised",
            "primaryCut",
            "timedOut",
            "falseAccept",
            "hostile",
            "scanStatic",
            "scanApply",
            "otherPatchRefused",
        ),
    ),
    EXECUTION: (
        (
            "inv_group_stopped",
            "inv_signal_before_reap",
            "inv_container_gone",
            "inv_outcome_known",
            "inv_timeout_sticky",
            "inv_cut_not_success",
            "inv_cancel_no_result",
            "inv_cleanup_bounded",
        ),
        (
            "cleanExit",
            "timedOutZero",
            "cutReturned",
            "escapedLocal",
            "removedAfterTimeout",
            "removalFailed",
            "neverStarted",
            "cancelled",
            "cancelledDocker",
            "cleanupInterrupted",
            "spawnFailed",
        ),
    ),
}
# Quint names violations only for multiple checks. Pair RLVR targets with
# capacity; ticket controls check every fixed invariant. Require exactly one failure.
CONTROLS = (
    ("relay_lineage", "buggySeedStep", 35, "inv_seed_trusted_promoted"),
    ("relay_lineage", "buggyDigestStep", 35, "inv_seed_digest_matches"),
    ("relay_lineage", "buggyProseStep", 35, "inv_handoff_no_prose"),
    ("relay_lineage", "buggyParentStep", 35, "inv_parent_matches_seed"),
    ("relay_lineage", "buggyBaseStep", 35, "inv_cumulative_base"),
    ("relay_lineage", "buggyLedgerStep", 35, "inv_ledger_monotone"),
    ("relay_lineage", "buggyFrontierStep", 35, "inv_frontier_monotone"),
    ("relay_lineage", "buggyRedrawStep", 35, "inv_stop_is_final"),
    *(
        (GW, op, 35, inv)
        for op, inv in zip(
            ("steal", "stale", "duplicate", "overflow", "leak"), FIXED[GW][0], strict=True
        )
    ),
    (THIN, "buggyBindStep", 35, "inv_single_guest_binding"),
    (THIN, "buggyChildDeleteStep", 35, "inv_never_delete_mounted_or_referenced"),
    (THIN, "buggyDeleteStep", 35, "inv_never_delete_mounted_or_referenced"),
    (THIN, "buggyWaterStep", 35, "inv_watermark_fail_closed"),
    (THIN, "buggyReuseStep", 35, "inv_no_live_id_recycle"),
    (THIN, "buggyRefsStep", 35, "inv_refcount_consistent"),
    *(
        (NET, f"buggy{name}Step", 35, inv)
        for name, inv in zip(
            ("Restart", "Install", "Bind", "Allow", "Reuse"), FIXED[NET][0], strict=True
        )
    ),
    (FLEET, "buggyPublishStep", 35, "inv_at_most_once_publish"),
    (FLEET, "buggyRetryStep", 35, "inv_at_most_once_publish"),
    (FLEET, "buggyLateStep", 35, "inv_no_publish_after_cancel"),
    (FLEET, "buggySplitStep", 35, "inv_batch_all_or_nothing"),
    (FLEET, "buggyLostStep", 35, "inv_evidence_held_until_settled"),
    (FLEET, "buggyMaskStep", 35, "inv_strict_jail_precedence"),
    (FLEET, "buggyCloseStep", 35, "inv_no_double_reader_close"),
    (FLEET, "buggyLeakStep", 35, "inv_stopped_clean"),
    (POOL, "buggyOverlapStep", 35, "inv_disjoint_pins"),
    (POOL, "buggyDirtyStep", 35, "inv_quarantined_never_allocated"),
    (POOL, "buggyLostStep", 35, "inv_pin_conservation"),
    (POOL, "buggyReleaseStep", 35, "inv_no_double_release"),
    (POOL, "buggyShapeStep", 35, "inv_pinned_requires_single_vcpu"),
    (POOL, "buggyCapacityStep", 35, "inv_capacity_bounds"),
    (RLVR, "buggyStep", 8, "inv_no_slot_deadlock"),
    (RLVR, "buggyStep", 1043, "inv_no_stranded_session_on_shutdown"),
    (RLVR, "buggyStep", 555, "inv_no_lock_order_inversion"),
    (TICKET, "unfencedStep", 35, "inv_launch_authority"),
    (TICKET, "wrongReceiptStep", 35, "inv_receipt_identity"),
    (TICKET, "buggyStep", 35, "inv_commit_before_launch"),
    (TICKET, "doubleSettleStep", 35, "inv_single_settlement"),
    (HIBERNATION, "buggyDualOwnerStep", 35, "inv_unique_runnable_owner"),
    (HIBERNATION, "buggyStaleThawStep", 35, "inv_no_stale_thaw"),
    (HIBERNATION, "buggyReadmitAbaStep", 35, "inv_no_stale_thaw"),
    (HIBERNATION, "buggyReuseAbortedGenStep", 35, "inv_no_stale_thaw"),
    (HIBERNATION, "buggyDoubleReleaseStep", 35, "inv_bounded_tokens_and_debt"),
    (HIBERNATION, "buggyUnpinBaseStep", 35, "inv_no_unpinned_dependency"),
    (HIBERNATION, "buggyEpochMismatchStep", 35, "inv_matched_disk_mem_epoch"),
    (HIBERNATION, "buggyReviveTerminalStep", 35, "inv_terminal_monotonic"),
    (HIBERNATION, "buggyWitnessSleepStep", 35, "inv_no_witness_sleep"),
    (WITNESS, "skipBind", 35, "inv_order"),
    (WITNESS, "scanHostile", 35, "inv_verdict"),
    (WITNESS, "otherPatch", 35, "inv_patch_bound"),
    (WITNESS, "skipMutants", 35, "inv_pass_complete"),
    (WITNESS, "ignoreRefusal", 35, "inv_pass_complete"),
    (WITNESS, "countCut", 35, "inv_mutant_conclusive"),
    (WITNESS, "unchallenged", 35, "inv_evidence"),
    (EXECUTION, "leaderOnly", 35, "inv_group_stopped"),
    (EXECUTION, "reapFirst", 35, "inv_signal_before_reap"),
    (EXECUTION, "ignoreKept", 35, "inv_container_gone"),
    (EXECUTION, "unknownReturns", 35, "inv_outcome_known"),
    (EXECUTION, "lateExit", 35, "inv_timeout_sticky"),
    (EXECUTION, "cutPasses", 35, "inv_cut_not_success"),
    (EXECUTION, "cancelReturns", 35, "inv_cancel_no_result"),
    (EXECUTION, "cancelSkips", 35, "inv_cleanup_bounded"),
)


def invoke(quint: str, *args: str) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ, NO_COLOR="1")
    env.pop("FORCE_COLOR", None)
    return subprocess.run(
        [quint, *args],
        cwd=ROOT,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=90,
        check=False,
    )


def simulation(model: str, seed: int) -> list[str]:
    return [
        "run",
        str(SPECS / f"{model}.qnt"),
        "--backend=rust",
        "--n-threads=1",
        f"--seed={seed}",
        f"--max-samples={SAMPLES}",
        f"--max-steps={STEPS}",
        "--verbosity=1",
    ]


def failure(proc: subprocess.CompletedProcess[str]) -> int:
    print(f"FAIL (exit {proc.returncode}): {' '.join(proc.args)}\n{proc.stdout}", file=sys.stderr)
    return 1


def check(quint: str) -> int:
    version = invoke(quint, "--version")
    if version.returncode or version.stdout.strip() != "0.33.1":
        print("Expected Quint 0.33.1", file=sys.stderr)
        return failure(version)
    for path in sorted((ROOT / SPECS).glob("*.qnt")):
        verify(ROOT, path)
        declared = set(re.findall(r"\bval\s+(inv_\w+)", path.read_text()))
        if path.stem not in FIXED or declared != set(FIXED[path.stem][0]):
            print(f"Invariant inventory mismatch: {path}: {sorted(declared)}", file=sys.stderr)
            return 1
        proc = invoke(quint, "typecheck", str(path.relative_to(ROOT)))
        if proc.returncode != 0:
            return failure(proc)
        print("PASS typecheck", path.name)

    for model, (invariants, witnesses) in FIXED.items():
        proc = invoke(
            quint, *simulation(model, 35), "--invariants", *invariants, "--witnesses", *witnesses
        )
        if proc.returncode != 0 or "[ok] No violation found" not in proc.stdout:
            return failure(proc)
        # Guard against vacuous success, e.g. a model that can only stutter.
        counts = re.findall(
            rf"^(\w+) was witnessed in ([1-9]\d*) trace\(s\) out of {SAMPLES} explored",
            proc.stdout,
            re.MULTILINE,
        )
        if set(dict(counts)) != set(witnesses):
            return failure(proc)
        print(f"PASS fixed {model} seed=35 samples={SAMPLES} steps={STEPS}", *invariants)
        print("  coverage", *(f"{name}={count}" for name, count in counts))

    for model, step, seed, target in CONTROLS:
        checks = FIXED[model][0] if model != RLVR else (target, "inv_capacity_bounds")
        if model == GW and step == "leak":
            # Freeing a pinned slot also violates inv_pin, even before stop.
            # Keep that earlier release witness from masking the shutdown fault.
            checks = tuple(name for name in checks if name != "inv_pin")
        proc = invoke(quint, *simulation(model, seed), f"--step={step}", "--invariants", *checks)
        violations = re.findall(r"^\s*\N{CROSS MARK} (\w+)$", proc.stdout, re.MULTILINE)
        if (
            proc.returncode != 1
            or "[violation]" not in proc.stdout
            or "error: Invariant violated" not in proc.stdout
            or violations != [target]
        ):
            return failure(proc)
        print(f"PASS counterexample {model} {target} step={step} seed={seed} exit=1")
    return 0


def main() -> int:
    quint = shutil.which("quint") or shutil.which(str(Path.home() / ".npm-global/bin/quint"))
    if not quint:
        print("Quint not found on PATH or in the global npm bin directory", file=sys.stderr)
        return 127
    try:
        return check(quint)
    except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
        print(f"FAIL running Quint: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
