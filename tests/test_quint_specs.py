"""Exercise the checked-in models via the same command used for local receipts."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPECS = ROOT / "specs/quint"
FLEET = "fleet_runner_lifecycle"
RLVR = "rlvr_session_lifecycle"
ENV = "rlvr_env_protocol"
TICKET = "jobticket_lifecycle"
HIBERNATION = "vm_hibernation_lifecycle"
RECOVERY = "durable_recovery"
HANDOFF = "firecracker_thin_handoff"
ADAPTER = "firecracker_hibernation_adapter"
ADAPTER_SUBREAPER = "adapter_subreaper_lifecycle"
COORD = "cluster_coordinator_lifecycle"
GROUNDING = "harness_grounding_lifecycle"
SRPS_RSI = "srps_harness_rsi_lifecycle"
OUTBOX = "ticket_issuer_outbox_lifecycle"
SNAPSHOTS = "snapshot_tiers_lifecycle"
REMOTE = "remote_witness_lifecycle"
LIFECYCLES = (
    SNAPSHOTS,
    "portfolio_allocation",
    "gpu_slot_pool_lifecycle",
    "referee_two_gate",
    "map_elites_archive",
    "task_ownership",
    "harness_turns",
    OUTBOX,
    "relay_lineage",
    "gateway_lease_lifecycle",
    "inference_gateway_lifecycle",
    RLVR,
    ENV,
    TICKET,
    "dm_thin_storage",
    "v2_network_grants",
    FLEET,
    "live_gate_lifecycle",
    "multi_host_witness_quorum",
    "worker_witness_pool",
    HIBERNATION,
    "witness_attempt",
    "sandbox_execution",
    RECOVERY,
    ADAPTER,
    HANDOFF,
    ADAPTER_SUBREAPER,
    COORD,
    GROUNDING,
    SRPS_RSI,
    REMOTE,
)


def run_check(env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-B", "scripts/check_quint.py"],
        cwd=ROOT,
        text=True,
        capture_output=True,
        env=env,
        check=False,
    )


@pytest.mark.parametrize("model", LIFECYCLES)
def test_lifecycle_spec_exists(model: str) -> None:
    path = SPECS / f"{model}.qnt"
    assert path.is_file()
    assert f"module {model} " in path.read_text(encoding="utf-8")


def test_missing_quint_is_not_a_passing_receipt(tmp_path: Path) -> None:
    env = dict(os.environ, HOME=str(tmp_path), PATH=str(tmp_path))
    result = run_check(env)
    assert result.returncode == 127
    assert "Quint not found" in result.stderr
    assert not result.stdout


def test_lifecycle_simulations() -> None:
    result = run_check()
    print(result.stdout, end="")
    assert result.returncode == 0, result.stdout + result.stderr
    lines = result.stdout.splitlines()
    for path in SPECS.glob("*.qnt"):
        assert f"PASS typecheck {path.name}" in lines
    for model in LIFECYCLES:
        prefix = f"PASS fixed {model} seed=35 samples=2000 steps=40 "
        receipt = next(line for line in lines if line.startswith(prefix))
        source = (SPECS / f"{model}.qnt").read_text(encoding="utf-8")
        invariants = set(re.findall(r"\bval (inv_\w+)\s*=", source))
        assert invariants and set(receipt.removeprefix(prefix).split()) == invariants
    assert {line for line in lines if line.startswith("PASS counterexample")} == {
        f"PASS counterexample {SNAPSHOTS} inv_capacity step=overcommit seed=35 exit=1",
        f"PASS counterexample {SNAPSHOTS} inv_private_quota step=overdraw seed=35 exit=1",
        f"PASS counterexample {SNAPSHOTS} inv_device_reserve step=overfill seed=35 exit=1",
        f"PASS counterexample {SNAPSHOTS} inv_lease_count step=keepCount seed=35 exit=1",
        f"PASS counterexample {SNAPSHOTS} inv_reader_files step=moveRead seed=35 exit=1",
        f"PASS counterexample {SNAPSHOTS} inv_pins step=pull seed=35 exit=1",
        f"PASS counterexample {SNAPSHOTS} inv_reader_files step=undoBlind seed=35 exit=1",
        f"PASS counterexample {SNAPSHOTS} inv_committed_files step=commitFirst seed=35 exit=1",
        f"PASS counterexample {SNAPSHOTS} inv_committed_files step=eraseFirst seed=35 exit=1",
        f"PASS counterexample {SNAPSHOTS} inv_fenced_base step=admitFenced seed=35 exit=1",
        f"PASS counterexample {SNAPSHOTS} inv_fenced_base step=publishFenced seed=35 exit=1",
        f"PASS counterexample {SNAPSHOTS} inv_eviction_helps step=greedy seed=35 exit=1",
        f"PASS counterexample {SNAPSHOTS} inv_no_silent_loss step=dropMove seed=35 exit=1",
        f"PASS counterexample {SNAPSHOTS} inv_recovered step=sweepNames seed=35 exit=1",
        f"PASS counterexample {SNAPSHOTS} inv_recovered step=keepMarked seed=35 exit=1",
        "PASS counterexample portfolio_allocation inv_worker_room step=overbook seed=35 exit=1",
        "PASS counterexample portfolio_allocation inv_hill_max step=overfill seed=35 exit=1",
        "PASS counterexample portfolio_allocation inv_inference step=crossTier seed=35 exit=1",
        "PASS counterexample portfolio_allocation inv_eligible step=wakePaused seed=35 exit=1",
        "PASS counterexample portfolio_allocation inv_eligible step=useDrained seed=35 exit=1",
        "PASS counterexample portfolio_allocation inv_totals step=miscount seed=35 exit=1",
        "PASS counterexample portfolio_allocation inv_minimums step=lowFirst seed=35 exit=1",
        "PASS counterexample portfolio_allocation inv_exhausted step=oneRound seed=35 exit=1",
        "PASS counterexample portfolio_allocation inv_proportional step=strict seed=35 exit=1",
        "PASS counterexample portfolio_allocation inv_placement step=firstFit seed=35 exit=1",
        "PASS counterexample portfolio_allocation inv_capped_flag step=flagFull seed=35 exit=1",
        "PASS counterexample gpu_slot_pool_lifecycle inv_reserve step=reuseDirty seed=35 exit=1",
        "PASS counterexample gpu_slot_pool_lifecycle inv_refusal step=partial seed=35 exit=1",
        "PASS counterexample gpu_slot_pool_lifecycle inv_release step=splitLease seed=35 exit=1",
        "PASS counterexample gpu_slot_pool_lifecycle inv_teardown step=forgetDirty seed=35 exit=1",
        "PASS counterexample gpu_slot_pool_lifecycle inv_quarantine step=skipActive seed=35 exit=1",
        "PASS counterexample gpu_slot_pool_lifecycle inv_clear step=clearLive seed=35 exit=1",
        "PASS counterexample referee_two_gate inv_two_gate step=uncertain seed=35 exit=1",
        "PASS counterexample referee_two_gate inv_disabled step=forceDisabled seed=35 exit=1",
        "PASS counterexample referee_two_gate inv_single step=dropStop seed=35 exit=1",
        "PASS counterexample referee_two_gate inv_minimums step=early seed=35 exit=1",
        "PASS counterexample referee_two_gate inv_advisory step=trustBench seed=35 exit=1",
        "PASS counterexample referee_two_gate inv_streak step=resetIgnored seed=35 exit=1",
        "PASS counterexample map_elites_archive inv_bin step=binStep seed=35 exit=1",
        "PASS counterexample map_elites_archive inv_capacity step=overflowStep seed=35 exit=1",
        "PASS counterexample map_elites_archive inv_history step=forgetStep seed=35 exit=1",
        "PASS counterexample map_elites_archive inv_duplicate step=reuseStep seed=35 exit=1",
        "PASS counterexample map_elites_archive inv_baseline step=baselineStep seed=35 exit=1",
        "PASS counterexample map_elites_archive inv_dominance step=weakStep seed=35 exit=1",
        "PASS counterexample map_elites_archive inv_victim step=victimStep seed=35 exit=1",
        "PASS counterexample map_elites_archive inv_champion step=tieStep seed=35 exit=1",
        "PASS counterexample map_elites_archive inv_counters step=creditStep seed=35 exit=1",
        "PASS counterexample map_elites_archive inv_parents step=excludeStep seed=35 exit=1",
        "PASS counterexample map_elites_archive inv_parents step=reserveStep seed=35 exit=1",
        "PASS counterexample task_ownership inv_create step=overwrite seed=35 exit=1",
        "PASS counterexample task_ownership inv_claim step=steal seed=35 exit=1",
        "PASS counterexample task_ownership inv_complete step=foreign seed=35 exit=1",
        "PASS counterexample task_ownership inv_dependency step=bypass seed=35 exit=1",
        "PASS counterexample task_ownership inv_release step=reopen seed=35 exit=1",
        "PASS counterexample task_ownership inv_refusal step=dirtyDenial seed=35 exit=1",
        "PASS counterexample harness_turns inv_slots step=extra seed=35 exit=1",
        "PASS counterexample harness_turns inv_quarantine step=forget seed=35 exit=1",
        "PASS counterexample harness_turns inv_alias step=split seed=35 exit=1",
        "PASS counterexample harness_turns inv_solved step=repeatSolved seed=35 exit=1",
        "PASS counterexample harness_turns inv_promotion step=regress seed=35 exit=1",
        "PASS counterexample harness_turns inv_parent step=move seed=35 exit=1",
        "PASS counterexample harness_turns inv_cursor step=skipSecond seed=35 exit=1",
        "PASS counterexample harness_turns inv_terminal step=lateRetry seed=35 exit=1",
        f"PASS counterexample {OUTBOX} inv_one_ticket_per_nonce step=buggyPublishStep seed=35 exit=1",
        f"PASS counterexample {OUTBOX} inv_published_never_reclaimed step=buggyReclaimStep seed=35 exit=1",
        f"PASS counterexample {OUTBOX} inv_nonce_redeemed_or_refused step=buggyHoldStep seed=35 exit=1",
        f"PASS counterexample {OUTBOX} inv_launch_after_stored_commit step=buggyDispatchStep seed=35 exit=1",
        f"PASS counterexample {OUTBOX} inv_at_most_one_launch step=buggyLaunchStep seed=35 exit=1",
        f"PASS counterexample {OUTBOX} inv_no_child_after_finalize step=buggyFenceStep seed=35 exit=1",
        f"PASS counterexample {OUTBOX} inv_zero_report_is_true step=buggyFateStep seed=35 exit=1",
        f"PASS counterexample {OUTBOX} inv_undispatched_not_ambiguous step=buggyClosingStep seed=35 exit=1",
        f"PASS counterexample {OUTBOX} inv_open_after_reconcile step=buggyAdoptStep seed=35 exit=1",
        f"PASS counterexample {OUTBOX} inv_settled_by_own_receipt step=buggyForeignStep seed=35 exit=1",
        f"PASS counterexample {OUTBOX} inv_single_settlement step=buggySettleStep seed=35 exit=1",
        f"PASS counterexample {OUTBOX} inv_ack_has_issuer_record step=buggyAckStep seed=35 exit=1",
        f"PASS counterexample {OUTBOX} inv_no_orphan_child step=buggyOrphanStep seed=35 exit=1",
        f"PASS counterexample {OUTBOX} inv_one_unacknowledged_write step=buggyAppendStep seed=35 exit=1",
        f"PASS counterexample {OUTBOX} inv_issuer_history_linear step=buggyForkStep seed=35 exit=1",
        f"PASS counterexample {OUTBOX} inv_anchor_in_journal step=buggyAnchorStep seed=35 exit=1",
        f"PASS counterexample {OUTBOX} inv_acked_rows_stored step=buggyHeldStep seed=35 exit=1",
        f"PASS counterexample {OUTBOX} inv_retry_same_batch step=buggyRotateStep seed=35 exit=1",
        "PASS counterexample relay_lineage inv_seed_trusted_promoted step=buggySeedStep seed=35 exit=1",
        "PASS counterexample relay_lineage inv_seed_digest_matches step=buggyDigestStep seed=35 exit=1",
        "PASS counterexample relay_lineage inv_handoff_no_prose step=buggyProseStep seed=35 exit=1",
        "PASS counterexample relay_lineage inv_parent_matches_seed step=buggyParentStep seed=35 exit=1",
        "PASS counterexample relay_lineage inv_cumulative_base step=buggyBaseStep seed=35 exit=1",
        "PASS counterexample relay_lineage inv_ledger_monotone step=buggyLedgerStep seed=35 exit=1",
        "PASS counterexample relay_lineage inv_frontier_monotone step=buggyFrontierStep seed=35 exit=1",
        "PASS counterexample relay_lineage inv_stop_is_final step=buggyRedrawStep seed=35 exit=1",
        "PASS counterexample inference_gateway_lifecycle inv_permit step=overflow seed=35 exit=1",
        "PASS counterexample inference_gateway_lifecycle inv_auth step=stale seed=35 exit=1",
        "PASS counterexample inference_gateway_lifecycle inv_budget step=ignoreHeld seed=35 exit=1",
        "PASS counterexample inference_gateway_lifecycle inv_charge step=late seed=35 exit=1",
        "PASS counterexample inference_gateway_lifecycle inv_replay step=redispatch seed=35 exit=1",
        "PASS counterexample inference_gateway_lifecycle inv_publish step=obsolete seed=35 exit=1",
        "PASS counterexample inference_gateway_lifecycle inv_retire step=recycle seed=35 exit=1",
        "PASS counterexample gateway_lease_lifecycle inv_pin step=steal seed=35 exit=1",
        "PASS counterexample gateway_lease_lifecycle inv_fence step=stale seed=35 exit=1",
        "PASS counterexample gateway_lease_lifecycle inv_once step=duplicate seed=35 exit=1",
        "PASS counterexample gateway_lease_lifecycle inv_bound step=overflow seed=35 exit=1",
        "PASS counterexample gateway_lease_lifecycle inv_stop step=leak seed=35 exit=1",
        "PASS counterexample dm_thin_storage inv_single_guest_binding step=buggyBindStep seed=35 exit=1",
        "PASS counterexample dm_thin_storage inv_never_delete_mounted_or_referenced step=buggyChildDeleteStep seed=35 exit=1",
        "PASS counterexample dm_thin_storage inv_never_delete_mounted_or_referenced step=buggyDeleteStep seed=35 exit=1",
        "PASS counterexample dm_thin_storage inv_watermark_fail_closed step=buggyWaterStep seed=35 exit=1",
        "PASS counterexample dm_thin_storage inv_no_live_id_recycle step=buggyReuseStep seed=35 exit=1",
        "PASS counterexample dm_thin_storage inv_refcount_consistent step=buggyRefsStep seed=35 exit=1",
        "PASS counterexample v2_network_grants inv_quarantine_enforced step=buggyRestartStep seed=35 exit=1",
        "PASS counterexample v2_network_grants inv_fail_closed_rule_install step=buggyInstallStep seed=35 exit=1",
        "PASS counterexample v2_network_grants inv_unique_grant_binding step=buggyBindStep seed=35 exit=1",
        "PASS counterexample v2_network_grants inv_no_egress_without_live_grant step=buggyAllowStep seed=35 exit=1",
        "PASS counterexample v2_network_grants inv_generation_monotonic step=buggyReuseStep seed=35 exit=1",
        "PASS counterexample live_gate_lifecycle inv_preflight step=admitInvalid seed=35 exit=1",
        "PASS counterexample live_gate_lifecycle inv_preflight step=permanentIO seed=35 exit=1",
        "PASS counterexample live_gate_lifecycle inv_order step=skipBase seed=35 exit=1",
        "PASS counterexample live_gate_lifecycle inv_verdict step=lengthHostile seed=35 exit=1",
        "PASS counterexample live_gate_lifecycle inv_verdict step=applyError seed=35 exit=1",
        "PASS counterexample live_gate_lifecycle inv_verdict step=baseVacuous seed=35 exit=1",
        "PASS counterexample live_gate_lifecycle inv_read step=ignoreRead seed=35 exit=1",
        "PASS counterexample live_gate_lifecycle inv_read step=ignoreScan seed=35 exit=1",
        "PASS counterexample live_gate_lifecycle inv_output step=earlyOutput seed=35 exit=1",
        "PASS counterexample live_gate_lifecycle inv_output step=ignoreTarget seed=35 exit=1",
        "PASS counterexample live_gate_lifecycle inv_jail step=nodeOverride seed=35 exit=1",
        "PASS counterexample live_gate_lifecycle inv_jail step=hostOverride seed=35 exit=1",
        "PASS counterexample live_gate_lifecycle inv_signal step=earlyForce seed=35 exit=1",
        "PASS counterexample live_gate_lifecycle inv_signal step=noForce seed=35 exit=1",
        f"PASS counterexample {FLEET} inv_at_most_once_publish step=buggyPublishStep seed=35 exit=1",
        f"PASS counterexample {FLEET} inv_at_most_once_publish step=buggyRetryStep seed=35 exit=1",
        f"PASS counterexample {FLEET} inv_no_publish_after_cancel step=buggyLateStep seed=35 exit=1",
        f"PASS counterexample {FLEET} inv_batch_all_or_nothing step=buggySplitStep seed=35 exit=1",
        f"PASS counterexample {FLEET} inv_evidence_held_until_settled step=buggyLostStep seed=35 exit=1",
        f"PASS counterexample {FLEET} inv_strict_jail_precedence step=buggyMaskStep seed=35 exit=1",
        f"PASS counterexample {FLEET} inv_no_double_reader_close step=buggyCloseStep seed=35 exit=1",
        f"PASS counterexample {FLEET} inv_stopped_clean step=buggyLeakStep seed=35 exit=1",
        f"PASS counterexample {FLEET} inv_reader_accounted step=buggyUnownedCloseStep seed=35 exit=1",
        f"PASS counterexample {FLEET} inv_reader_accounted step=buggyUncountedCloseStep seed=35 exit=1",
        "PASS counterexample multi_host_witness_quorum inv_capacity step=buggyCapacityStep seed=35 exit=1",
        "PASS counterexample multi_host_witness_quorum inv_binding step=buggyBindingStep seed=35 exit=1",
        "PASS counterexample multi_host_witness_quorum inv_independence step=buggyIndependenceStep seed=35 exit=1",
        "PASS counterexample multi_host_witness_quorum inv_threshold step=buggyThresholdStep seed=35 exit=1",
        "PASS counterexample multi_host_witness_quorum inv_retry step=buggyRetryStep seed=35 exit=1",
        "PASS counterexample worker_witness_pool inv_disjoint_pins step=buggyOverlapStep seed=35 exit=1",
        "PASS counterexample worker_witness_pool inv_quarantined_never_allocated step=buggyDirtyStep seed=35 exit=1",
        "PASS counterexample worker_witness_pool inv_pin_conservation step=buggyLostStep seed=35 exit=1",
        "PASS counterexample worker_witness_pool inv_no_double_release step=buggyReleaseStep seed=35 exit=1",
        "PASS counterexample worker_witness_pool inv_pinned_requires_single_vcpu step=buggyShapeStep seed=35 exit=1",
        "PASS counterexample worker_witness_pool inv_capacity_bounds step=buggyCapacityStep seed=35 exit=1",
        f"PASS counterexample {RLVR} inv_no_slot_deadlock step=buggyStep seed=8 exit=1",
        f"PASS counterexample {RLVR} inv_no_stranded_session_on_shutdown step=buggyStep seed=1043 exit=1",
        f"PASS counterexample {RLVR} inv_no_lock_order_inversion step=buggyStep seed=555 exit=1",
        f"PASS counterexample {RLVR} inv_shutdown_drained step=buggyStopStep seed=35 exit=1",
        f"PASS counterexample {RLVR} inv_capacity_bounds step=buggyLeakStep seed=35 exit=1",
        f"PASS counterexample {RLVR} inv_capacity_bounds step=buggyOverbookStep seed=35 exit=1",
        f"PASS counterexample {RLVR} inv_capacity_bounds step=buggySelfGradeStep seed=35 exit=1",
        f"PASS counterexample {ENV} inv_one_rpc step=unlocked seed=35 exit=1",
        f"PASS counterexample {ENV} inv_no_late_work step=closing seed=35 exit=1",
        f"PASS counterexample {ENV} inv_no_late_work step=thaw seed=35 exit=1",
        f"PASS counterexample {ENV} inv_one_evidence step=reverify seed=35 exit=1",
        f"PASS counterexample {ENV} inv_score_kept step=forget seed=35 exit=1",
        f"PASS counterexample {ENV} inv_no_early_reap step=clock seed=35 exit=1",
        f"PASS counterexample {ENV} inv_one_delete step=twice seed=35 exit=1",
        f"PASS counterexample {TICKET} inv_launch_authority step=unfencedStep seed=35 exit=1",
        f"PASS counterexample {TICKET} inv_receipt_identity step=wrongReceiptStep seed=35 exit=1",
        f"PASS counterexample {TICKET} inv_commit_before_launch step=buggyStep seed=35 exit=1",
        f"PASS counterexample {TICKET} inv_single_settlement step=doubleSettleStep seed=35 exit=1",
        f"PASS counterexample {TICKET} inv_at_most_one_launch step=retryLaunchStep seed=35 exit=1",
        f"PASS counterexample {TICKET} inv_no_release_after_commit step=refundCommittedStep seed=35 exit=1",
        f"PASS counterexample {TICKET} inv_capacity_accounting step=leakSlotStep seed=35 exit=1",
        f"PASS counterexample {TICKET} inv_deadlines step=extendDeadlineStep seed=35 exit=1",
        f"PASS counterexample {HIBERNATION} inv_bounded_tokens_and_debt step=buggyLogicalStep seed=35 exit=1",
        f"PASS counterexample {HIBERNATION} inv_unique_runnable_owner step=buggyDualOwnerStep seed=35 exit=1",
        f"PASS counterexample {HIBERNATION} inv_no_stale_thaw step=buggyStaleThawStep seed=35 exit=1",
        f"PASS counterexample {HIBERNATION} inv_no_stale_thaw step=buggyReadmitAbaStep seed=35 exit=1",
        f"PASS counterexample {HIBERNATION} inv_no_stale_thaw step=buggyReuseAbortedGenStep seed=35 exit=1",
        f"PASS counterexample {HIBERNATION} inv_bounded_tokens_and_debt step=buggyDoubleReleaseStep seed=35 exit=1",
        f"PASS counterexample {HIBERNATION} inv_no_unpinned_dependency step=buggyUnpinBaseStep seed=35 exit=1",
        f"PASS counterexample {HIBERNATION} inv_matched_disk_mem_epoch step=buggyEpochMismatchStep seed=35 exit=1",
        f"PASS counterexample {HIBERNATION} inv_terminal_monotonic step=buggyReviveTerminalStep seed=35 exit=1",
        f"PASS counterexample {HIBERNATION} inv_no_witness_sleep step=buggyWitnessSleepStep seed=35 exit=1",
        "PASS counterexample witness_attempt inv_order step=skipBind seed=35 exit=1",
        "PASS counterexample witness_attempt inv_verdict step=scanHostile seed=35 exit=1",
        "PASS counterexample witness_attempt inv_patch_bound step=otherPatch seed=35 exit=1",
        "PASS counterexample witness_attempt inv_pass_complete step=skipMutants seed=35 exit=1",
        "PASS counterexample witness_attempt inv_pass_complete step=ignoreRefusal seed=35 exit=1",
        "PASS counterexample witness_attempt inv_mutant_conclusive step=countCut seed=35 exit=1",
        "PASS counterexample witness_attempt inv_evidence step=unchallenged seed=35 exit=1",
        "PASS counterexample witness_attempt inv_mutant_conclusive step=countInconclusive seed=35 exit=1",
        "PASS counterexample witness_attempt inv_verdict step=blameCheckerFailure seed=35 exit=1",
        "PASS counterexample witness_attempt inv_evidence step=unsignedOracle seed=35 exit=1",
        "PASS counterexample sandbox_execution inv_group_stopped step=leaderOnly seed=35 exit=1",
        "PASS counterexample sandbox_execution inv_signal_before_reap step=reapFirst seed=35 exit=1",
        "PASS counterexample sandbox_execution inv_container_gone step=ignoreKept seed=35 exit=1",
        "PASS counterexample sandbox_execution inv_outcome_known step=unknownReturns seed=35 exit=1",
        "PASS counterexample sandbox_execution inv_timeout_sticky step=lateExit seed=35 exit=1",
        "PASS counterexample sandbox_execution inv_cut_not_success step=cutPasses seed=35 exit=1",
        "PASS counterexample sandbox_execution inv_cancel_no_result step=cancelReturns seed=35 exit=1",
        "PASS counterexample sandbox_execution inv_cleanup_bounded step=cancelSkips seed=35 exit=1",
        f"PASS counterexample {RECOVERY} inv_sealed_only step=eagerStep seed=35 exit=1",
        f"PASS counterexample {RECOVERY} inv_barrier_atomic step=tornStep seed=35 exit=1",
        f"PASS counterexample {RECOVERY} inv_tail_survives step=forgetStep seed=35 exit=1",
        f"PASS counterexample {RECOVERY} inv_replay_equal step=staleStep seed=35 exit=1",
        f"PASS counterexample {RECOVERY} inv_budget_cap step=overStep seed=35 exit=1",
        f"PASS counterexample {RECOVERY} inv_cost_within step=dearStep seed=35 exit=1",
        f"PASS counterexample {RECOVERY} inv_no_rewind step=rewindStep seed=35 exit=1",
        f"PASS counterexample {RECOVERY} inv_bundle_exact step=trustStep seed=35 exit=1",
        f"PASS counterexample {RECOVERY} inv_terminal_final step=rewriteStep seed=35 exit=1",
        f"PASS counterexample {RECOVERY} inv_pause_bound step=endlessStep seed=35 exit=1",
        f"PASS counterexample {RECOVERY} inv_tier step=pureStep seed=35 exit=1",
        f"PASS counterexample {ADAPTER} inv_isolated step=badTraffic seed=35 exit=1",
        f"PASS counterexample {ADAPTER} inv_verified step=badProof seed=35 exit=1",
        f"PASS counterexample {ADAPTER} inv_reclaimed step=badRelease seed=35 exit=1",
        f"PASS counterexample {ADAPTER} inv_unique step=badWake seed=35 exit=1",
        f"PASS counterexample {ADAPTER} inv_safeRollback step=badRollback seed=35 exit=1",
        f"PASS counterexample {HANDOFF} inv_one_live_guest step=buggyShareStep seed=35 exit=1",
        f"PASS counterexample {HANDOFF} inv_open_device_stays_mapped step=buggyForceStep seed=35 exit=1",
        f"PASS counterexample {HANDOFF} inv_open_device_stays_mapped step=buggyDeleteStep seed=35 exit=1",
        f"PASS counterexample {HANDOFF} inv_bound_snapshot_not_retired step=buggyRetireStep seed=35 exit=1",
        f"PASS counterexample {HANDOFF} inv_policy_before_boot step=buggyPolicyStep seed=35 exit=1",
        f"PASS counterexample {HANDOFF} inv_active_snapshot_accounted step=buggySkipStep seed=35 exit=1",
        f"PASS counterexample {HANDOFF} inv_active_snapshot_accounted step=buggyForgetStep seed=35 exit=1",
        f"PASS counterexample {HANDOFF} inv_no_live_id_reuse step=buggyReuseStep seed=35 exit=1",
        f"PASS counterexample {HANDOFF} inv_clean_close_means_vmm_gone step=buggyCleanStep seed=35 exit=1",
        f"PASS counterexample {ADAPTER_SUBREAPER} inv_no_double_close step=buggyDoubleCloseStep seed=35 exit=1",
        f"PASS counterexample {ADAPTER_SUBREAPER} inv_pipes_closed_on_settle step=buggyPipeLeakStep seed=35 exit=1",
        f"PASS counterexample {ADAPTER_SUBREAPER} inv_exit_status_preserved step=buggyMaskExitStep seed=35 exit=1",
        f"PASS counterexample {ADAPTER_SUBREAPER} inv_exit_status_preserved step=buggyStopMaskStep seed=35 exit=1",
        f"PASS counterexample {ADAPTER_SUBREAPER} inv_exit_status_preserved step=buggyLateStopRecordStep seed=35 exit=1",
        f"PASS counterexample {ADAPTER_SUBREAPER} inv_drained_requires_empty_tree step=buggyEarlyDrainStep seed=35 exit=1",
        f"PASS counterexample {ADAPTER_SUBREAPER} inv_no_stale_pgid_signal step=buggyStalePgidStep seed=35 exit=1",
        f"PASS counterexample {ADAPTER_SUBREAPER} inv_cleanup_timeout_fails_closed step=buggyCleanupIgnoreStep seed=35 exit=1",
        f"PASS counterexample {ADAPTER_SUBREAPER} inv_subreaper_gates_spawn step=buggySubreaperSpawnStep seed=35 exit=1",
        f"PASS counterexample {ADAPTER_SUBREAPER} inv_boot_cancel_prevents_spawn step=buggyBootCancelSpawnStep seed=35 exit=1",
        f"PASS counterexample {COORD} inv_unique_live_lease_per_slot step=stealStep seed=35 exit=1",
        f"PASS counterexample {COORD} inv_unique_live_lease_per_slot step=peerStep seed=35 exit=1",
        f"PASS counterexample {COORD} inv_unique_live_lease_per_slot step=displaceStep seed=35 exit=1",
        f"PASS counterexample {COORD} inv_stale_write_rejected step=revokedStep seed=35 exit=1",
        f"PASS counterexample {COORD} inv_stale_write_rejected step=retiredStep seed=35 exit=1",
        f"PASS counterexample {COORD} inv_stale_write_rejected step=expiredStep seed=35 exit=1",
        f"PASS counterexample {COORD} inv_stale_write_rejected step=receiptStep seed=35 exit=1",
        f"PASS counterexample {COORD} inv_no_duplicate_finding_in_window step=duplicateStep seed=35 exit=1",
        f"PASS counterexample {COORD} inv_no_duplicate_finding_in_window step=burstStep seed=35 exit=1",
        f"PASS counterexample {COORD} inv_chain_and_budget_monotone step=overspendStep seed=35 exit=1",
        f"PASS counterexample {COORD} inv_chain_and_budget_monotone step=capStep seed=35 exit=1",
        f"PASS counterexample {COORD} inv_chain_and_budget_monotone step=forgetStep seed=35 exit=1",
        f"PASS counterexample {COORD} inv_chain_and_budget_monotone step=forkStep seed=35 exit=1",
        f"PASS counterexample {COORD} inv_chain_and_budget_monotone step=leakStep seed=35 exit=1",
        f"PASS counterexample {COORD} inv_restart_fences_prior_generation step=surviveStep seed=35 exit=1",
        f"PASS counterexample {COORD} inv_restart_fences_prior_generation step=wideStep seed=35 exit=1",
        f"PASS counterexample {COORD} inv_restart_fences_prior_generation step=keepTokensStep seed=35 exit=1",
        f"PASS counterexample {GROUNDING} inv_ref_identity step=buggyRecycleStep seed=35 exit=1",
        f"PASS counterexample {GROUNDING} inv_action_hits_grounded_element step=buggyStaleRefStep seed=35 exit=1",
        f"PASS counterexample {GROUNDING} inv_pixels_only_without_match step=buggyPixelStep seed=35 exit=1",
        f"PASS counterexample {GROUNDING} inv_source_matches_action step=buggySourceStep seed=35 exit=1",
        f"PASS counterexample {GROUNDING} inv_action_keeps_observation step=buggyObservationStep seed=35 exit=1",
        f"PASS counterexample {GROUNDING} inv_export_keeps_pairs step=buggySwapStep seed=35 exit=1",
        f"PASS counterexample {GROUNDING} inv_step_export_clean step=buggyRawStep seed=35 exit=1",
        f"PASS counterexample {GROUNDING} inv_reward_identity step=buggyRewardStep seed=35 exit=1",
        f"PASS counterexample {GROUNDING} inv_dirty_identifier_refused step=buggyIdentifierStep seed=35 exit=1",
        f"PASS counterexample {GROUNDING} inv_address_matches_content step=buggyAddressStep seed=35 exit=1",
        f"PASS counterexample {GROUNDING} inv_no_laundered_address step=buggyLaunderStep seed=35 exit=1",
        f"PASS counterexample {GROUNDING} inv_record_clean step=buggyScrubStep seed=35 exit=1",
        f"PASS counterexample {GROUNDING} inv_admitted_once step=buggyDuplicateStep seed=35 exit=1",
        f"PASS counterexample {GROUNDING} inv_split_isolated step=buggySplitStep seed=35 exit=1",
        f"PASS counterexample {GROUNDING} inv_split_isolated step=buggyLeakStep seed=35 exit=1",
        f"PASS counterexample {GROUNDING} inv_receipt_bound step=buggyReceiptStep seed=35 exit=1",
        f"PASS counterexample {GROUNDING} inv_training_authorized step=buggyAuditStep seed=35 exit=1",
        f"PASS counterexample {GROUNDING} inv_training_has_signal step=buggySignalStep seed=35 exit=1",
        f"PASS counterexample {SRPS_RSI} inv_ticket_mode_valid step=buggyTicketModeStep seed=35 exit=1",
        f"PASS counterexample {SRPS_RSI} inv_failed_research_no_publish step=buggyFailedPublishStep seed=35 exit=1",
        f"PASS counterexample {SRPS_RSI} inv_publisher_witness_disjoint step=buggyKeyOverlapStep seed=35 exit=1",
        f"PASS counterexample {SRPS_RSI} inv_publication_recomputation_bound step=buggyRecompStep seed=35 exit=1",
        f"PASS counterexample {SRPS_RSI} inv_heldout_unleaked step=buggyHeldoutLeakStep seed=35 exit=1",
        f"PASS counterexample {SRPS_RSI} inv_claims_supported step=buggyBadClaimStep seed=35 exit=1",
        f"PASS counterexample {SRPS_RSI} inv_incomplete_never_valid step=buggyIncompleteValidStep seed=35 exit=1",
        f"PASS counterexample {SRPS_RSI} inv_proposer_blinded step=buggyUnblindProposerStep seed=35 exit=1",
        f"PASS counterexample {SRPS_RSI} inv_promotion_fail_closed step=buggyGateBypassStep seed=35 exit=1",
        f"PASS counterexample {SRPS_RSI} inv_ledger_monotonic_chain step=buggyLedgerReuseStep seed=35 exit=1",
        f"PASS counterexample {SRPS_RSI} inv_ledger_monotonic_chain step=buggyLedgerTruncateStep seed=35 exit=1",
        f"PASS counterexample {SRPS_RSI} inv_rollback_target_verified step=buggyUnverifiedRollbackStep seed=35 exit=1",
        f"PASS counterexample {SRPS_RSI} inv_rollback_guard_anchored step=buggyUnanchoredRollbackStep seed=35 exit=1",
        f"PASS counterexample {SRPS_RSI} inv_earlier_regression_sticky step=buggyStickyHoldStep seed=35 exit=1",
        f"PASS counterexample {SRPS_RSI} inv_retired_artifacts_excluded step=buggyRetiredBaselineStep seed=35 exit=1",
        f"PASS counterexample {REMOTE} inv_deadline step=lateRetry seed=35 exit=1",
        f"PASS counterexample {REMOTE} inv_reservation step=changedHost seed=35 exit=1",
        f"PASS counterexample {REMOTE} inv_nonce step=reuseNonce seed=35 exit=1",
        f"PASS counterexample {REMOTE} inv_parent step=swapParent seed=35 exit=1",
        f"PASS counterexample {REMOTE} inv_mirror step=skipMirror seed=35 exit=1",
        f"PASS counterexample {REMOTE} inv_signature step=skipSignature seed=35 exit=1",
        f"PASS counterexample {REMOTE} inv_hostile step=countAccepted seed=35 exit=1",
        f"PASS counterexample {REMOTE} inv_cap step=promote seed=35 exit=1",
        f"PASS counterexample {REMOTE} inv_receipt step=trustDraft seed=35 exit=1",
    }


def test_critical_drift_inputs_are_pinned() -> None:
    # Independent floors catch coordinated pruning of the manifest and model headers.
    coverage = json.loads((SPECS / "coverage.json").read_text())
    required = {
        "durable_recovery": {
            "src/swarmlab/cluster/recovery_bundle.py",
            "src/swarmlab/cluster/resume.py",
            "src/swarmlab/core/durable_recovery.py",
        },
        "firecracker_thin_handoff": {
            "src/swarmlab/cluster/worker_daemon.py",
            "src/swarmlab/core/firecracker_thin_handoff.py",
            "src/swarmlab/core/thin_storage.py",
            "src/swarmlab/sandbox/firecracker.py",
            "src/swarmlab/sandbox/hibernation_adapter.py",
            "src/swarmlab/sandbox/thin_storage.py",
        },
        "fleet_runner_lifecycle": {
            "src/swarmlab/cluster/fleet_runner.py",
            "src/swarmlab/cluster/witness_admission.py",
            "src/swarmlab/contracts/ledger_db.py",
            "src/swarmlab/core/fleet_runner.py",
            "src/swarmlab/harness/live_agent.py",
        },
        "gateway_lease_lifecycle": {
            "src/swarmlab/cluster/gateway_lease.py",
            "src/swarmlab/core/gateway_lease.py",
        },
        "jobticket_lifecycle": {
            "src/swarmlab/cluster/redemption.py",
            "src/swarmlab/cluster/ticket_issuer.py",
            "src/swarmlab/cluster/worker_ticket.py",
            "src/swarmlab/core/jobticket.py",
            "tests/test_itf_jobticket.py",
        },
        "multi_host_witness_quorum": {
            "src/swarmlab/cluster/witness_admission.py",
            "src/swarmlab/cluster/witness_quorum_audit.py",
            "src/swarmlab/core/multi_host_witness_quorum.py",
            "src/swarmlab/mcp/witness.py",
        },
        "relay_lineage": {
            "src/swarmlab/core/relay.py",
            "tests/test_relay_itf.py",
        },
        "rlvr_session_lifecycle": {
            "src/swarmlab/core/rlvr_session.py",
            "src/swarmlab/rlvr/env_server.py",
        },
    }
    for model, paths in required.items():
        assert paths <= set(coverage[model]), model


def test_drift_rejects_changed_source(tmp_path: Path) -> None:
    import runpy
    import shutil
    from collections.abc import Callable
    from typing import cast

    verify = cast(
        Callable[[Path, Path], None],
        runpy.run_path(str(ROOT / "scripts/check_spec_drift.py"))["verify"],
    )
    spec = SPECS / f"{RLVR}.qnt"
    for name in spec.read_text().splitlines()[0].split(": ")[1].split(", "):
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)
    verify(tmp_path, spec)
    (tmp_path / "src/swarmlab/core/rlvr_session.py").write_text("# changed")
    with pytest.raises(ValueError, match="covered files changed"):
        verify(tmp_path, spec)


@pytest.mark.parametrize("spec", sorted(SPECS.glob("*.qnt")), ids=lambda path: path.stem)
def test_drift_rejects_rehashed_subset(spec: Path, tmp_path: Path) -> None:
    import hashlib
    import runpy
    import shutil

    directory = shutil.copytree(SPECS, tmp_path / "quint")
    source = "src/swarmlab/core/relay.py"
    digest = hashlib.sha256(source.encode() + b"\0" + (ROOT / source).read_bytes() + b"\0")
    changed = directory / spec.name
    changed.write_text(
        f"// covered_files: {source}\n// last_checked_digest: {digest.hexdigest()}\n"
    )
    verify = runpy.run_path(str(ROOT / "scripts/check_spec_drift.py"))["verify"]
    with pytest.raises(ValueError, match="drift inputs differ"):
        verify(ROOT, changed)
    changed.unlink()
    with pytest.raises(ValueError, match="Quint coverage mismatch"):
        verify(ROOT, next(directory.glob("*.qnt")))
