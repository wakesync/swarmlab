#!/usr/bin/env python3
"""Typecheck the lifecycle specs and replay seeded simulations and negative controls."""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from check_spec_drift import verify

ROOT = Path(__file__).resolve().parents[1]
SPECS = Path("specs/quint")
RLVR = "rlvr_session_lifecycle"
ENV = "rlvr_env_protocol"
TICKET = "jobticket_lifecycle"
SAMPLES = 2000
STEPS = 40
QUORUM = "multi_host_witness_quorum"
POOL = "worker_witness_pool"
THIN = "dm_thin_storage"
NET = "v2_network_grants"
FLEET = "fleet_runner_lifecycle"
GW = "gateway_lease_lifecycle"
IG = "inference_gateway_lifecycle"
HIBERNATION = "vm_hibernation_lifecycle"
WITNESS = "witness_attempt"
EXECUTION = "sandbox_execution"
RECOVERY = "durable_recovery"
HANDOFF = "firecracker_thin_handoff"
ADAPTER = "firecracker_hibernation_adapter"
ADAPTER_SUBREAPER = "adapter_subreaper_lifecycle"
COORD = "cluster_coordinator_lifecycle"
GROUNDING = "harness_grounding_lifecycle"
SRPS_RSI = "srps_harness_rsi_lifecycle"
OUTBOX = "ticket_issuer_outbox_lifecycle"
SNAPSHOTS = "snapshot_tiers_lifecycle"
MAP_ELITES = "map_elites_archive"
REMOTE = "remote_witness_lifecycle"
FIXED = {
    SNAPSHOTS: (
        (
            "inv_capacity",
            "inv_private_quota",
            "inv_device_reserve",
            "inv_lease_count",
            "inv_reader_files",
            "inv_pins",
            "inv_committed_files",
            "inv_fenced_base",
            "inv_eviction_helps",
            "inv_no_silent_loss",
            "inv_recovered",
        ),
        (
            "evictedToFit",
            "evictedToMove",
            "demoted",
            "staleCopy",
            "deltaPublished",
            "crashedMidDelete",
            "crashedMidMove",
            "crashedMidEviction",
            "recoveredLive",
            "hollowFence",
            "fencedWhileWriting",
            "removalRetried",
            "rowLeftBehind",
        ),
    ),
    "portfolio_allocation": (
        (
            "inv_worker_room",
            "inv_hill_max",
            "inv_inference",
            "inv_eligible",
            "inv_totals",
            "inv_minimums",
            "inv_exhausted",
            "inv_proportional",
            "inv_placement",
            "inv_capped_flag",
        ),
        (
            "reassigned",
            "minimumsCutByCompute",
            "minimumsCutByInference",
            "oneTierFull",
            "anyUsesBothTiers",
            "laterRound",
            "split",
            "packed",
            "saturatedUsed",
            "pausedSkipped",
            "workerSkipped",
            "allServed",
        ),
    ),
    "gpu_slot_pool_lifecycle": (
        (
            "inv_reserve",
            "inv_refusal",
            "inv_release",
            "inv_teardown",
            "inv_quarantine",
            "inv_clear",
        ),
        (
            "paired",
            "independent",
            "filtered",
            "exhausted",
            "splitDenied",
            "dirtyPairReleased",
            "markedLive",
            "clearDenied",
            "restored",
        ),
    ),
    "referee_two_gate": (
        (
            "inv_two_gate",
            "inv_disabled",
            "inv_single",
            "inv_minimums",
            "inv_advisory",
            "inv_streak",
        ),
        (
            "atThreshold",
            "doubtful",
            "fallback",
            "singleRegression",
            "advisoryPass",
            "improved",
            "ignoredMiddle",
        ),
    ),
    MAP_ELITES: (
        (
            "inv_bin",
            "inv_capacity",
            "inv_history",
            "inv_duplicate",
            "inv_baseline",
            "inv_dominance",
            "inv_victim",
            "inv_champion",
            "inv_counters",
            "inv_parents",
        ),
        (
            "added",
            "replaced",
            "evicted",
            "fullDenied",
            "floorDenied",
            "overridden",
            "exactNoise",
            "stale",
            "tied",
            "pulled",
            "credited",
            "reserved",
            "excluded",
            "explored",
        ),
    ),
    REMOTE: (
        (
            "inv_deadline",
            "inv_reservation",
            "inv_nonce",
            "inv_parent",
            "inv_mirror",
            "inv_signature",
            "inv_hostile",
            "inv_cap",
            "inv_receipt",
        ),
        ("recovered", "fenced", "capped", "hostileDrift", "refusedReplay"),
    ),
    "task_ownership": (
        ("inv_create", "inv_claim", "inv_complete", "inv_dependency", "inv_release", "inv_refusal"),
        ("contention", "released", "direct", "waiting", "terminal"),
    ),
    "harness_turns": (
        (
            "inv_slots",
            "inv_quarantine",
            "inv_alias",
            "inv_solved",
            "inv_promotion",
            "inv_parent",
            "inv_cursor",
            "inv_terminal",
        ),
        ("repaired", "capped", "pinned", "sharedTimeout", "skipped", "timedOut"),
    ),
    OUTBOX: (
        (
            "inv_one_ticket_per_nonce",
            "inv_published_never_reclaimed",
            "inv_nonce_redeemed_or_refused",
            "inv_launch_after_stored_commit",
            "inv_at_most_one_launch",
            "inv_no_child_after_finalize",
            "inv_zero_report_is_true",
            "inv_undispatched_not_ambiguous",
            "inv_open_after_reconcile",
            "inv_settled_by_own_receipt",
            "inv_single_settlement",
            "inv_ack_has_issuer_record",
            "inv_no_orphan_child",
            "inv_one_unacknowledged_write",
            "inv_issuer_history_linear",
            "inv_anchor_in_journal",
            "inv_acked_rows_stored",
            "inv_retry_same_batch",
        ),
        (
            "racedSigners",
            "lateSignerDiscarded",
            "holdCancelled",
            "unusedReleased",
            "settled",
            "crashedBeforeDispatch",
            "staleCreatePending",
            "foreignQuarantined",
            "settledReplyLost",
            "childLost",
            "deadlineMissed",
            "prefixAcked",
            "replyLost",
            "forkCaught",
            "rollbackRetired",
        ),
    ),
    COORD: (
        (
            "inv_unique_live_lease_per_slot",
            "inv_stale_write_rejected",
            "inv_no_duplicate_finding_in_window",
            "inv_chain_and_budget_monotone",
            "inv_restart_fences_prior_generation",
        ),
        (
            "leaseAcquired",
            "expiredReclaimed",
            "peersShareSlot",
            "exclusiveConflict",
            "placementDisplaced",
            "expiredWriteRejected",
            "retiredWriteRejected",
            "revokedWriteRejected",
            "mismatchSkipped",
            "burstLimited",
            "duplicateSuppressed",
            "repeatedAfterWindow",
            "restartKeptPeer",
            "restartRetiredAll",
            "reopenRevoked",
            "budgetRefused",
            "capRefused",
        ),
    ),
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
    IG: (
        (
            "inv_permit",
            "inv_auth",
            "inv_budget",
            "inv_charge",
            "inv_replay",
            "inv_publish",
            "inv_retire",
        ),
        (
            "full",
            "lateFinish",
            "pending",
            "replayed",
            "refused",
            "retired",
            "overshoot",
            "fenced",
            "billedTwice",
            "removed",
            "outlived",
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
    "live_gate_lifecycle": (
        (
            "inv_preflight",
            "inv_order",
            "inv_verdict",
            "inv_read",
            "inv_output",
            "inv_jail",
            "inv_signal",
        ),
        (
            "skippedPin",
            "checkedPin",
            "transient",
            "invalidPin",
            "plainOK",
            "combinedOK",
            "baseOnlyOK",
            "hostile",
            "vacuous",
            "overlength",
            "badBase",
            "unreadable",
            "scanFailed",
            "primaryFailed",
            "noTargets",
            "targetsOK",
            "targetsBad",
            "deniedHost",
            "deniedNode",
            "relaxed",
            "graceful",
            "forced",
            "closed",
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
    QUORUM: (
        ("inv_capacity", "inv_binding", "inv_independence", "inv_threshold", "inv_retry"),
        ("converged", "sharedOwner", "driftFenced", "deferred", "retried", "refused"),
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
    ENV: (
        (
            "inv_one_rpc",
            "inv_no_late_work",
            "inv_one_evidence",
            "inv_score_kept",
            "inv_no_early_reap",
            "inv_one_delete",
        ),
        (
            "repeatedStep",
            "lostScore",
            "ledgerRetry",
            "closeWaits",
            "stopDuringStep",
            "reaped",
            "remoteLeft",
        ),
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
            "strongProvenLimited",
            "unchallengedPass",
            "weakPass",
            "mutantAccepted",
            "mutantCut",
            "mutantWeaker",
            "mutantInconclusive",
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
    RECOVERY: (
        (
            "inv_sealed_only",
            "inv_barrier_atomic",
            "inv_tail_survives",
            "inv_replay_equal",
            "inv_budget_cap",
            "inv_cost_within",
            "inv_no_rewind",
            "inv_bundle_exact",
            "inv_terminal_final",
            "inv_pause_bound",
            "inv_tier",
        ),
        (
            "twoRounds",
            "crashedInSeal",
            "crashedMidRound",
            "restoredPaused",
            "restoredTail",
            "exportedAhead",
            "forkRefused",
            "rewindRefused",
            "damagedRefused",
            "cutRefused",
            "mixedSealed",
            "backToFirstSku",
            "limitReached",
            "capReached",
            "zeroCeiling",
            "terminalPaid",
        ),
    ),
    ADAPTER: (
        ("inv_isolated", "inv_verified", "inv_reclaimed", "inv_unique", "inv_safeRollback"),
        ("ready", "retried", "quarantined", "resumed"),
    ),
    HANDOFF: (
        (
            "inv_one_live_guest",
            "inv_open_device_stays_mapped",
            "inv_bound_snapshot_not_retired",
            "inv_policy_before_boot",
            "inv_active_snapshot_accounted",
            "inv_no_live_id_reuse",
            "inv_clean_close_means_vmm_gone",
        ),
        (
            "bothAttached",
            "partialLeftover",
            "unboundQueued",
            "boundAfterFailedAttempt",
            "closedWithoutPolicy",
            "cleanCloseQueued",
            "queuedWhileAttached",
            "openedAfterSessionEnd",
            "refusedWhileAttached",
            "reclaimedAfterUncertain",
            "survivedRestart",
            "freshIdBesideSurvivor",
        ),
    ),
    ADAPTER_SUBREAPER: (
        (
            "inv_no_double_close",
            "inv_pipes_closed_on_settle",
            "inv_exit_status_preserved",
            "inv_drained_requires_empty_tree",
            "inv_no_stale_pgid_signal",
            "inv_cleanup_timeout_fails_closed",
            "inv_subreaper_gates_spawn",
            "inv_boot_cancel_prevents_spawn",
        ),
        (
            "normalOk",
            "spawnFailedClean",
            "autoReapedNonzero",
            "autoReapedSignaled",
            "autoReapedCrash",
            "competingSignalDrained",
            "twoDescendantsCompeting",
            "cleanupTimedOut",
            "subreaperDenied",
            "timeoutStopped",
            "cancelStopped",
            "timeoutDuringNormalDrain",
            "bootCancelled",
        ),
    ),
    GROUNDING: (
        (
            "inv_ref_identity",
            "inv_action_hits_grounded_element",
            "inv_action_keeps_observation",
            "inv_pixels_only_without_match",
            "inv_source_matches_action",
            "inv_export_keeps_pairs",
            "inv_step_export_clean",
            "inv_reward_identity",
            "inv_dirty_identifier_refused",
            "inv_address_matches_content",
            "inv_no_laundered_address",
            "inv_record_clean",
            "inv_admitted_once",
            "inv_split_isolated",
            "inv_receipt_bound",
            "inv_training_authorized",
            "inv_training_has_signal",
        ),
        (
            "refReissued",
            "refKeptAcrossSnapshots",
            "pixelStep",
            "staleRefPending",
            "stepDenied",
            "twoStepsExported",
            "stepsFromTwoObservations",
            "rawReaddressed",
            "redactedRowRefused",
            "forgedRewardRefused",
            "foreignReceiptRefused",
            "leakRefused",
            "improvingPrepared",
            "preparedFromLedger",
            "failedAuditRefused",
        ),
    ),
    SRPS_RSI: (
        (
            "inv_ticket_mode_valid",
            "inv_failed_research_no_publish",
            "inv_publisher_witness_disjoint",
            "inv_publication_recomputation_bound",
            "inv_heldout_unleaked",
            "inv_claims_supported",
            "inv_incomplete_never_valid",
            "inv_proposer_blinded",
            "inv_promotion_fail_closed",
            "inv_ledger_monotonic_chain",
            "inv_rollback_target_verified",
            "inv_rollback_guard_anchored",
            "inv_earlier_regression_sticky",
            "inv_retired_artifacts_excluded",
        ),
        (
            "pubVerifiedValid",
            "pubEmpiricalIncomplete",
            "pubKeyOverlapRefused",
            "pubRecompRefused",
            "pubHeldoutLeakRefused",
            "pubClaimRefused",
            "proposerBlindedRefusal",
            "promotionRefused",
            "promotionSucceeded",
            "baselineAccepted",
            "rollbackExecuted",
            "stickyEarlierWarn",
            "guardRefusedUnanchored",
            "retiredArtifactPreserved",
        ),
    ),
}
# Quint names violations only for multiple checks. Pair RLVR targets with
# capacity; ticket controls check every fixed invariant. Require exactly one failure.
CONTROLS = (
    (SNAPSHOTS, "overcommit", 35, "inv_capacity"),
    (SNAPSHOTS, "overdraw", 35, "inv_private_quota"),
    (SNAPSHOTS, "overfill", 35, "inv_device_reserve"),
    (SNAPSHOTS, "keepCount", 35, "inv_lease_count"),
    (SNAPSHOTS, "moveRead", 35, "inv_reader_files"),
    (SNAPSHOTS, "pull", 35, "inv_pins"),
    (SNAPSHOTS, "undoBlind", 35, "inv_reader_files"),
    (SNAPSHOTS, "commitFirst", 35, "inv_committed_files"),
    (SNAPSHOTS, "eraseFirst", 35, "inv_committed_files"),
    (SNAPSHOTS, "admitFenced", 35, "inv_fenced_base"),
    (SNAPSHOTS, "publishFenced", 35, "inv_fenced_base"),
    (SNAPSHOTS, "greedy", 35, "inv_eviction_helps"),
    (SNAPSHOTS, "dropMove", 35, "inv_no_silent_loss"),
    (SNAPSHOTS, "sweepNames", 35, "inv_recovered"),
    (SNAPSHOTS, "keepMarked", 35, "inv_recovered"),
    ("portfolio_allocation", "overbook", 35, "inv_worker_room"),
    ("portfolio_allocation", "overfill", 35, "inv_hill_max"),
    ("portfolio_allocation", "crossTier", 35, "inv_inference"),
    ("portfolio_allocation", "wakePaused", 35, "inv_eligible"),
    ("portfolio_allocation", "useDrained", 35, "inv_eligible"),
    ("portfolio_allocation", "miscount", 35, "inv_totals"),
    ("portfolio_allocation", "lowFirst", 35, "inv_minimums"),
    ("portfolio_allocation", "oneRound", 35, "inv_exhausted"),
    ("portfolio_allocation", "strict", 35, "inv_proportional"),
    ("portfolio_allocation", "firstFit", 35, "inv_placement"),
    ("portfolio_allocation", "flagFull", 35, "inv_capped_flag"),
    ("gpu_slot_pool_lifecycle", "reuseDirty", 35, "inv_reserve"),
    ("gpu_slot_pool_lifecycle", "partial", 35, "inv_refusal"),
    ("gpu_slot_pool_lifecycle", "splitLease", 35, "inv_release"),
    ("gpu_slot_pool_lifecycle", "forgetDirty", 35, "inv_teardown"),
    ("gpu_slot_pool_lifecycle", "skipActive", 35, "inv_quarantine"),
    ("gpu_slot_pool_lifecycle", "clearLive", 35, "inv_clear"),
    ("referee_two_gate", "uncertain", 35, "inv_two_gate"),
    ("referee_two_gate", "forceDisabled", 35, "inv_disabled"),
    ("referee_two_gate", "dropStop", 35, "inv_single"),
    ("referee_two_gate", "early", 35, "inv_minimums"),
    ("referee_two_gate", "trustBench", 35, "inv_advisory"),
    ("referee_two_gate", "resetIgnored", 35, "inv_streak"),
    (MAP_ELITES, "binStep", 35, "inv_bin"),
    (MAP_ELITES, "overflowStep", 35, "inv_capacity"),
    (MAP_ELITES, "forgetStep", 35, "inv_history"),
    (MAP_ELITES, "reuseStep", 35, "inv_duplicate"),
    (MAP_ELITES, "baselineStep", 35, "inv_baseline"),
    (MAP_ELITES, "weakStep", 35, "inv_dominance"),
    (MAP_ELITES, "victimStep", 35, "inv_victim"),
    (MAP_ELITES, "tieStep", 35, "inv_champion"),
    (MAP_ELITES, "creditStep", 35, "inv_counters"),
    (MAP_ELITES, "excludeStep", 35, "inv_parents"),
    (MAP_ELITES, "reserveStep", 35, "inv_parents"),
    *(
        (REMOTE, fault, 35, invariant)
        for fault, invariant in zip(
            (
                "lateRetry",
                "changedHost",
                "reuseNonce",
                "swapParent",
                "skipMirror",
                "skipSignature",
                "countAccepted",
                "promote",
                "trustDraft",
            ),
            FIXED[REMOTE][0],
            strict=True,
        )
    ),
    ("task_ownership", "overwrite", 35, "inv_create"),
    ("task_ownership", "steal", 35, "inv_claim"),
    ("task_ownership", "foreign", 35, "inv_complete"),
    ("task_ownership", "bypass", 35, "inv_dependency"),
    ("task_ownership", "reopen", 35, "inv_release"),
    ("task_ownership", "dirtyDenial", 35, "inv_refusal"),
    ("harness_turns", "extra", 35, "inv_slots"),
    ("harness_turns", "forget", 35, "inv_quarantine"),
    ("harness_turns", "split", 35, "inv_alias"),
    ("harness_turns", "repeatSolved", 35, "inv_solved"),
    ("harness_turns", "regress", 35, "inv_promotion"),
    ("harness_turns", "move", 35, "inv_parent"),
    ("harness_turns", "skipSecond", 35, "inv_cursor"),
    ("harness_turns", "lateRetry", 35, "inv_terminal"),
    (OUTBOX, "buggyPublishStep", 35, "inv_one_ticket_per_nonce"),
    (OUTBOX, "buggyReclaimStep", 35, "inv_published_never_reclaimed"),
    (OUTBOX, "buggyHoldStep", 35, "inv_nonce_redeemed_or_refused"),
    (OUTBOX, "buggyDispatchStep", 35, "inv_launch_after_stored_commit"),
    (OUTBOX, "buggyLaunchStep", 35, "inv_at_most_one_launch"),
    (OUTBOX, "buggyFenceStep", 35, "inv_no_child_after_finalize"),
    (OUTBOX, "buggyFateStep", 35, "inv_zero_report_is_true"),
    (OUTBOX, "buggyClosingStep", 35, "inv_undispatched_not_ambiguous"),
    (OUTBOX, "buggyAdoptStep", 35, "inv_open_after_reconcile"),
    (OUTBOX, "buggyForeignStep", 35, "inv_settled_by_own_receipt"),
    (OUTBOX, "buggySettleStep", 35, "inv_single_settlement"),
    (OUTBOX, "buggyAckStep", 35, "inv_ack_has_issuer_record"),
    (OUTBOX, "buggyOrphanStep", 35, "inv_no_orphan_child"),
    (OUTBOX, "buggyAppendStep", 35, "inv_one_unacknowledged_write"),
    (OUTBOX, "buggyForkStep", 35, "inv_issuer_history_linear"),
    (OUTBOX, "buggyAnchorStep", 35, "inv_anchor_in_journal"),
    (OUTBOX, "buggyHeldStep", 35, "inv_acked_rows_stored"),
    (OUTBOX, "buggyRotateStep", 35, "inv_retry_same_batch"),
    *(
        (COORD, f"{fault}Step", 35, inv)
        for inv, faults in zip(
            FIXED[COORD][0],
            (
                ("steal", "peer", "displace"),
                ("revoked", "retired", "expired", "receipt"),
                ("duplicate", "burst"),
                ("overspend", "cap", "forget", "fork", "leak"),
                ("survive", "wide", "keepTokens"),
            ),
            strict=True,
        )
        for fault in faults
    ),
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
    *(
        (IG, op, 35, inv)
        for op, inv in zip(
            ("overflow", "stale", "ignoreHeld", "late", "redispatch", "obsolete", "recycle"),
            FIXED[IG][0],
            strict=True,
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
    ("live_gate_lifecycle", "admitInvalid", 35, "inv_preflight"),
    ("live_gate_lifecycle", "permanentIO", 35, "inv_preflight"),
    ("live_gate_lifecycle", "skipBase", 35, "inv_order"),
    ("live_gate_lifecycle", "lengthHostile", 35, "inv_verdict"),
    ("live_gate_lifecycle", "applyError", 35, "inv_verdict"),
    ("live_gate_lifecycle", "baseVacuous", 35, "inv_verdict"),
    ("live_gate_lifecycle", "ignoreRead", 35, "inv_read"),
    ("live_gate_lifecycle", "ignoreScan", 35, "inv_read"),
    ("live_gate_lifecycle", "earlyOutput", 35, "inv_output"),
    ("live_gate_lifecycle", "ignoreTarget", 35, "inv_output"),
    ("live_gate_lifecycle", "nodeOverride", 35, "inv_jail"),
    ("live_gate_lifecycle", "hostOverride", 35, "inv_jail"),
    ("live_gate_lifecycle", "earlyForce", 35, "inv_signal"),
    ("live_gate_lifecycle", "noForce", 35, "inv_signal"),
    (FLEET, "buggyPublishStep", 35, "inv_at_most_once_publish"),
    (FLEET, "buggyRetryStep", 35, "inv_at_most_once_publish"),
    (FLEET, "buggyLateStep", 35, "inv_no_publish_after_cancel"),
    (FLEET, "buggySplitStep", 35, "inv_batch_all_or_nothing"),
    (FLEET, "buggyLostStep", 35, "inv_evidence_held_until_settled"),
    (FLEET, "buggyMaskStep", 35, "inv_strict_jail_precedence"),
    (FLEET, "buggyCloseStep", 35, "inv_no_double_reader_close"),
    (FLEET, "buggyLeakStep", 35, "inv_stopped_clean"),
    (FLEET, "buggyUnownedCloseStep", 35, "inv_reader_accounted"),
    (FLEET, "buggyUncountedCloseStep", 35, "inv_reader_accounted"),
    (QUORUM, "buggyCapacityStep", 35, "inv_capacity"),
    (QUORUM, "buggyBindingStep", 35, "inv_binding"),
    (QUORUM, "buggyIndependenceStep", 35, "inv_independence"),
    (QUORUM, "buggyThresholdStep", 35, "inv_threshold"),
    (QUORUM, "buggyRetryStep", 35, "inv_retry"),
    (POOL, "buggyOverlapStep", 35, "inv_disjoint_pins"),
    (POOL, "buggyDirtyStep", 35, "inv_quarantined_never_allocated"),
    (POOL, "buggyLostStep", 35, "inv_pin_conservation"),
    (POOL, "buggyReleaseStep", 35, "inv_no_double_release"),
    (POOL, "buggyShapeStep", 35, "inv_pinned_requires_single_vcpu"),
    (POOL, "buggyCapacityStep", 35, "inv_capacity_bounds"),
    (RLVR, "buggyStep", 8, "inv_no_slot_deadlock"),
    (RLVR, "buggyStep", 1043, "inv_no_stranded_session_on_shutdown"),
    (RLVR, "buggyStep", 555, "inv_no_lock_order_inversion"),
    (RLVR, "buggyStopStep", 35, "inv_shutdown_drained"),
    (RLVR, "buggyLeakStep", 35, "inv_capacity_bounds"),
    (RLVR, "buggyOverbookStep", 35, "inv_capacity_bounds"),
    (RLVR, "buggySelfGradeStep", 35, "inv_capacity_bounds"),
    (ENV, "unlocked", 35, "inv_one_rpc"),
    (ENV, "closing", 35, "inv_no_late_work"),
    (ENV, "thaw", 35, "inv_no_late_work"),
    (ENV, "reverify", 35, "inv_one_evidence"),
    (ENV, "forget", 35, "inv_score_kept"),
    (ENV, "clock", 35, "inv_no_early_reap"),
    (ENV, "twice", 35, "inv_one_delete"),
    (TICKET, "unfencedStep", 35, "inv_launch_authority"),
    (TICKET, "wrongReceiptStep", 35, "inv_receipt_identity"),
    (TICKET, "buggyStep", 35, "inv_commit_before_launch"),
    (TICKET, "doubleSettleStep", 35, "inv_single_settlement"),
    (TICKET, "retryLaunchStep", 35, "inv_at_most_one_launch"),
    (TICKET, "refundCommittedStep", 35, "inv_no_release_after_commit"),
    (TICKET, "leakSlotStep", 35, "inv_capacity_accounting"),
    (TICKET, "extendDeadlineStep", 35, "inv_deadlines"),
    (HIBERNATION, "buggyLogicalStep", 35, "inv_bounded_tokens_and_debt"),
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
    (WITNESS, "countInconclusive", 35, "inv_mutant_conclusive"),
    (WITNESS, "blameCheckerFailure", 35, "inv_verdict"),
    (WITNESS, "unsignedOracle", 35, "inv_evidence"),
    (EXECUTION, "leaderOnly", 35, "inv_group_stopped"),
    (EXECUTION, "reapFirst", 35, "inv_signal_before_reap"),
    (EXECUTION, "ignoreKept", 35, "inv_container_gone"),
    (EXECUTION, "unknownReturns", 35, "inv_outcome_known"),
    (EXECUTION, "lateExit", 35, "inv_timeout_sticky"),
    (EXECUTION, "cutPasses", 35, "inv_cut_not_success"),
    (EXECUTION, "cancelReturns", 35, "inv_cancel_no_result"),
    (EXECUTION, "cancelSkips", 35, "inv_cleanup_bounded"),
    *(
        (RECOVERY, f"{fault}Step", 35, inv)
        for fault, inv in zip(
            (
                "eager",
                "torn",
                "forget",
                "stale",
                "over",
                "dear",
                "rewind",
                "trust",
                "rewrite",
                "endless",
                "pure",
            ),
            FIXED[RECOVERY][0],
            strict=True,
        )
    ),
    (ADAPTER, "badTraffic", 35, "inv_isolated"),
    (ADAPTER, "badProof", 35, "inv_verified"),
    (ADAPTER, "badRelease", 35, "inv_reclaimed"),
    (ADAPTER, "badWake", 35, "inv_unique"),
    (ADAPTER, "badRollback", 35, "inv_safeRollback"),
    (HANDOFF, "buggyShareStep", 35, "inv_one_live_guest"),
    (HANDOFF, "buggyForceStep", 35, "inv_open_device_stays_mapped"),
    (HANDOFF, "buggyDeleteStep", 35, "inv_open_device_stays_mapped"),
    (HANDOFF, "buggyRetireStep", 35, "inv_bound_snapshot_not_retired"),
    (HANDOFF, "buggyPolicyStep", 35, "inv_policy_before_boot"),
    (HANDOFF, "buggySkipStep", 35, "inv_active_snapshot_accounted"),
    (HANDOFF, "buggyForgetStep", 35, "inv_active_snapshot_accounted"),
    (HANDOFF, "buggyReuseStep", 35, "inv_no_live_id_reuse"),
    (HANDOFF, "buggyCleanStep", 35, "inv_clean_close_means_vmm_gone"),
    (ADAPTER_SUBREAPER, "buggyDoubleCloseStep", 35, "inv_no_double_close"),
    (ADAPTER_SUBREAPER, "buggyPipeLeakStep", 35, "inv_pipes_closed_on_settle"),
    (ADAPTER_SUBREAPER, "buggyMaskExitStep", 35, "inv_exit_status_preserved"),
    (ADAPTER_SUBREAPER, "buggyStopMaskStep", 35, "inv_exit_status_preserved"),
    (ADAPTER_SUBREAPER, "buggyLateStopRecordStep", 35, "inv_exit_status_preserved"),
    (ADAPTER_SUBREAPER, "buggyEarlyDrainStep", 35, "inv_drained_requires_empty_tree"),
    (ADAPTER_SUBREAPER, "buggyStalePgidStep", 35, "inv_no_stale_pgid_signal"),
    (ADAPTER_SUBREAPER, "buggyCleanupIgnoreStep", 35, "inv_cleanup_timeout_fails_closed"),
    (ADAPTER_SUBREAPER, "buggySubreaperSpawnStep", 35, "inv_subreaper_gates_spawn"),
    (ADAPTER_SUBREAPER, "buggyBootCancelSpawnStep", 35, "inv_boot_cancel_prevents_spawn"),
    (GROUNDING, "buggyRecycleStep", 35, "inv_ref_identity"),
    (GROUNDING, "buggyStaleRefStep", 35, "inv_action_hits_grounded_element"),
    (GROUNDING, "buggyPixelStep", 35, "inv_pixels_only_without_match"),
    (GROUNDING, "buggySourceStep", 35, "inv_source_matches_action"),
    (GROUNDING, "buggyObservationStep", 35, "inv_action_keeps_observation"),
    (GROUNDING, "buggySwapStep", 35, "inv_export_keeps_pairs"),
    (GROUNDING, "buggyRawStep", 35, "inv_step_export_clean"),
    (GROUNDING, "buggyRewardStep", 35, "inv_reward_identity"),
    (GROUNDING, "buggyIdentifierStep", 35, "inv_dirty_identifier_refused"),
    (GROUNDING, "buggyAddressStep", 35, "inv_address_matches_content"),
    (GROUNDING, "buggyLaunderStep", 35, "inv_no_laundered_address"),
    (GROUNDING, "buggyScrubStep", 35, "inv_record_clean"),
    (GROUNDING, "buggyDuplicateStep", 35, "inv_admitted_once"),
    (GROUNDING, "buggySplitStep", 35, "inv_split_isolated"),
    (GROUNDING, "buggyLeakStep", 35, "inv_split_isolated"),
    (GROUNDING, "buggyReceiptStep", 35, "inv_receipt_bound"),
    (GROUNDING, "buggyAuditStep", 35, "inv_training_authorized"),
    (GROUNDING, "buggySignalStep", 35, "inv_training_has_signal"),
    (SRPS_RSI, "buggyTicketModeStep", 35, "inv_ticket_mode_valid"),
    (SRPS_RSI, "buggyFailedPublishStep", 35, "inv_failed_research_no_publish"),
    (SRPS_RSI, "buggyKeyOverlapStep", 35, "inv_publisher_witness_disjoint"),
    (SRPS_RSI, "buggyRecompStep", 35, "inv_publication_recomputation_bound"),
    (SRPS_RSI, "buggyHeldoutLeakStep", 35, "inv_heldout_unleaked"),
    (SRPS_RSI, "buggyBadClaimStep", 35, "inv_claims_supported"),
    (SRPS_RSI, "buggyIncompleteValidStep", 35, "inv_incomplete_never_valid"),
    (SRPS_RSI, "buggyUnblindProposerStep", 35, "inv_proposer_blinded"),
    (SRPS_RSI, "buggyGateBypassStep", 35, "inv_promotion_fail_closed"),
    (SRPS_RSI, "buggyLedgerReuseStep", 35, "inv_ledger_monotonic_chain"),
    (SRPS_RSI, "buggyLedgerTruncateStep", 35, "inv_ledger_monotonic_chain"),
    (SRPS_RSI, "buggyUnverifiedRollbackStep", 35, "inv_rollback_target_verified"),
    (SRPS_RSI, "buggyUnanchoredRollbackStep", 35, "inv_rollback_guard_anchored"),
    (SRPS_RSI, "buggyStickyHoldStep", 35, "inv_earlier_regression_sticky"),
    (SRPS_RSI, "buggyRetiredBaselineStep", 35, "inv_retired_artifacts_excluded"),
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


DEFAULT_JOBS = min(4, os.cpu_count() or 1)
MAX_JOBS = 64


def check(quint: str, jobs: int = DEFAULT_JOBS) -> int:
    try:
        pool = ThreadPoolExecutor(max_workers=jobs)
        try:
            return run_checks(quint, pool)
        finally:
            pool.shutdown(wait=True, cancel_futures=True)
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
        print(f"FAIL running Quint: {exc}", file=sys.stderr)
        return 1


def run_checks(quint: str, pool: ThreadPoolExecutor) -> int:
    def run(args: list[str]) -> subprocess.CompletedProcess[str]:
        try:
            return invoke(quint, *args)
        except Exception as exc:
            raise RuntimeError(f"{' '.join(args)}: {exc}") from exc

    version = run(["--version"])
    if version.returncode or version.stdout.strip() != "0.33.1":
        print("Expected Quint 0.33.1", file=sys.stderr)
        return failure(version)
    print("Quint", version.stdout.strip())
    paths = sorted((ROOT / SPECS).glob("*.qnt"))
    for path in paths:
        verify(ROOT, path)
        declared = set(re.findall(r"\bval\s+(inv_\w+)", path.read_text()))
        if path.stem not in FIXED or declared != set(FIXED[path.stem][0]):
            print(f"Invariant inventory mismatch: {path}: {sorted(declared)}", file=sys.stderr)
            return 1
    # map yields in input order, regardless of worker completion order.
    typechecks = (["typecheck", str(path.relative_to(ROOT))] for path in paths)
    for path, proc in zip(paths, pool.map(run, typechecks), strict=True):
        if proc.returncode != 0:
            return failure(proc)
        print("PASS typecheck", path.name)

    # Quint installs the Rust evaluator in ~/.quint on first use. Only fan
    # out the remaining simulations after one successful run warms the cache.
    def simulations() -> Iterator[subprocess.CompletedProcess[str]]:
        commands = (
            [*simulation(model, 35), "--invariants", *invariants, "--witnesses", *witnesses]
            for model, (invariants, witnesses) in FIXED.items()
        )
        first = next(commands, None)
        if first is None:
            return
        yield run(first)
        yield from pool.map(run, commands)

    for (model, (invariants, witnesses)), proc in zip(FIXED.items(), simulations(), strict=True):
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

    controls: list[list[str]] = []
    for model, step, seed, target in CONTROLS:
        checks = FIXED[model][0] if model != RLVR else (target, "inv_capacity_bounds")
        if model == RLVR and step != "buggyStep":
            # Only buggyStep combines defects. The other RLVR controls check every invariant.
            checks = FIXED[model][0]
        if model == GW and step == "leak":
            # Freeing a pinned slot also violates inv_pin, even before stop.
            # Keep that earlier release witness from masking the shutdown fault.
            checks = tuple(name for name in checks if name != "inv_pin")
        controls.append([*simulation(model, seed), f"--step={step}", "--invariants", *checks])
    for (model, step, seed, target), proc in zip(CONTROLS, pool.map(run, controls), strict=True):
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--jobs",
        type=int,
        default=os.environ.get("SWARMLAB_QUINT_JOBS", DEFAULT_JOBS),
        help="parallel checks (default: SWARMLAB_QUINT_JOBS or up to 4 CPUs)",
    )
    jobs = parser.parse_args().jobs
    if not 1 <= jobs <= MAX_JOBS:
        parser.error(f"--jobs must be 1..{MAX_JOBS}")
    quint = shutil.which("quint") or shutil.which(str(Path.home() / ".npm-global/bin/quint"))
    if not quint:
        print("Quint not found on PATH or in the global npm bin directory", file=sys.stderr)
        return 127
    return check(quint, jobs)


if __name__ == "__main__":
    raise SystemExit(main())
