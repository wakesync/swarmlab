#!/usr/bin/env python3
"""Tamper-evident deterministic gate runner for SwarmLab.

Inspired by dmarzzz/OpenSwarm's receipt-verified gate pattern:
- Hashes src/, tests/, scripts/, specs/, problems/, and root manifests before and after each gate.
- Fails if a gate mutates source trees or writes __pycache__ / bytecode into them.
- Emits structured JSON receipts under .runs/gates/.

Two orchestrators produce the same receipt shape:
- "smithers": delegates to .smithers/gate-runner.ts, which skips a gate whose
  narrowed read-set digest already has a passing result in the step cache.
- "python-fallback": runs every gate directly. Used with --no-smithers, when
  node or the sidecar dependencies are missing, or when the sidecar itself fails.
"""

from __future__ import annotations

import argparse
import contextlib
import errno
import hashlib
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Generator
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from types import FrameType
from typing import Any, Literal, TypedDict, cast

ROOT = Path(__file__).resolve().parent.parent
WATCHED_DIRS = ("src", "tests", "scripts", "specs", "problems")
QUINT_TEST = "tests/test_quint_specs.py::test_lifecycle_simulations"
WATCHED_FILES = ("pyproject.toml", "uv.lock", "AGENTS.md", "README.md")
FORBIDDEN_ARTIFACTS = ("__pycache__", ".pytest_cache", ".ruff_cache")
SIDECAR = ROOT / ".smithers"
# Exit codes of .smithers/gate-runner.ts that mean it ran the gates to completion.
RUNNER_COMPLETED = (0, 1)
# Below the 20-minute job limit in .github/workflows/ci.yml, so a hang still leaves a receipt.
DEFAULT_GATE_TIMEOUT_SECONDS = 900.0
# From best to worst.
VALID_VERDICTS = ("PASSED", "FAILED", "INFRA_FAIL")
MAX_JOBS = 64
CANCEL_POLL_SECONDS = 0.2
# Return code of a command whose exit status was lost. No real command can have it.
LOST_STATUS = -(2**31)

# Hosted runner seconds: sum JUnit testcase times per file across junit-shard-*.xml,
# then take the median of green runs 52629193918, 52630093519, 52632836320, 52632871354,
# 52633743724, 52634936226 and 52636947128 (of those that have the file), rounded to tenths
# with a positive floor. Files added later use the same method over green runs 53037866871,
# 53075907598, 53077941484, 53079112401, 53083654339, 53084390490 and 53085272500.
DEFAULT_TEST_SECONDS = 3
TEST_SECONDS: dict[str, float] = {
    "tests/test_ab_power_audit.py": 23.4,
    "tests/test_ab_report_receipts.py": 7.5,
    "tests/test_ab_report_referee.py": 123.7,
    "tests/test_ab_report_verifier.py": 177.4,
    "tests/test_adapter_eval_tigerstyle_bounds.py": 2.7,
    "tests/test_adapters_tigerstyle_bounds.py": 7.3,
    "tests/test_algo_opt_pack.py": 52.4,
    "tests/test_algo_process_safety.py": 0.5,
    "tests/test_anti_vacuity.py": 29.5,
    "tests/test_anytime_aupc.py": 139.7,
    "tests/test_arch_lint.py": 8.5,
    "tests/test_arch_matrix.py": 10.9,
    "tests/test_arena_benchmark.py": 25.6,
    "tests/test_arena_board_signer.py": 43.9,
    "tests/test_arena_board_verifier.py": 2.8,
    "tests/test_arena_canary_audit.py": 28.5,
    "tests/test_arena_submission_bundle.py": 101.2,
    "tests/test_arm_matcher.py": 82.6,
    "tests/test_asr_bounds_tiger24.py": 2.0,
    "tests/test_asr_turn_taking_fleet_pack.py": 59.2,
    "tests/test_asr_turn_taking_pack.py": 39.5,
    "tests/test_asr_turn_taking_standalone.py": 57.7,
    "tests/test_asr_turn_taking_transfer.py": 105.2,
    "tests/test_authz_dns_pep.py": 6.2,
    "tests/test_bakeoff.py": 1.1,
    "tests/test_board.py": 3.9,
    "tests/test_board_consistency_audit.py": 15.2,
    "tests/test_board_split_receipts.py": 22.3,
    "tests/test_board_tasks_schema.py": 0.1,
    "tests/test_bounded_helpers_tigerstyle_bounds.py": 0.1,
    "tests/test_bounded_io_common.py": 0.1,
    "tests/test_cedar_policies.py": 0.2,
    "tests/test_checkpoint_eval_diff.py": 43.2,
    "tests/test_cli.py": 1.3,
    "tests/test_cli_e2e.py": 2.0,
    "tests/test_cluster_ops_tigerstyle_bounds.py": 11.0,
    "tests/test_cluster_runtime.py": 5.8,
    "tests/test_cluster_tickets_tigerstyle_bounds.py": 1.3,
    "tests/test_cohort.py": 0.1,
    "tests/test_cohort_admission.py": 0.1,
    "tests/test_commit_golf_boot.py": 17.5,
    "tests/test_commit_golf_runner.py": 1.2,
    "tests/test_contracts_ledger.py": 0.1,
    "tests/test_contracts_tigerstyle_bounds.py": 5.9,
    "tests/test_contributor_doctor.py": 7.4,
    "tests/test_controlled_ab.py": 1.2,
    "tests/test_coord_diagnostics.py": 121.3,
    "tests/test_coordination_ablation.py": 95.1,
    "tests/test_coordinator_scale.py": 0.1,
    "tests/test_corpus_bridge_and_promotion.py": 14.1,
    "tests/test_corpus_bridge_r10.py": 2.3,
    "tests/test_corpus_bridge_r11.py": 14.4,
    "tests/test_corpus_bridge_r9.py": 2.4,
    "tests/test_corpus_manifest.py": 0.7,
    "tests/test_cpu_perf_regression.py": 107.5,
    "tests/test_cpu_scaling.py": 0.1,
    "tests/test_cyber_range.py": 0.5,
    "tests/test_dafny_bench.py": 2.5,
    "tests/test_dashboard.py": 14.6,
    "tests/test_dashboard_inbox_server.py": 10.8,
    "tests/test_decontamination.py": 72.3,
    "tests/test_differential_oracle.py": 7.6,
    "tests/test_dst_adapter_recovery.py": 0.6,
    "tests/test_dst_cluster.py": 0.4,
    "tests/test_dst_coordinator_board_fuzz.py": 37.4,
    "tests/test_dst_harness_livegate.py": 2.7,
    "tests/test_dst_journal_gateway.py": 0.5,
    "tests/test_dst_oracle.py": 1.7,
    "tests/test_dst_outbox_recovery_fuzz.py": 5.7,
    "tests/test_dst_relay_rlvr_quorum.py": 0.9,
    "tests/test_dst_rlvr_bridge.py": 50.3,
    "tests/test_ed25519.py": 0.1,
    "tests/test_eval_client.py": 6.7,
    "tests/test_eval_scorecard.py": 0.1,
    "tests/test_eval_suite.py": 0.1,
    "tests/test_export_loss_curve_dashboard.py": 2.4,
    "tests/test_external_contributor_quorum_e2e.py": 1.1,
    "tests/test_firecracker_cluster.py": 68.5,
    "tests/test_firecracker_thin_handoff_itf.py": 23.5,
    "tests/test_flashprove_adapter.py": 11.9,
    "tests/test_flashprove_mirror.py": 1.9,
    "tests/test_fleet_budget.py": 13.9,
    "tests/test_fleet_deferral.py": 50.7,
    "tests/test_fleet_dvr_board.py": 40.9,
    "tests/test_fleet_exit_codes.py": 8.1,
    "tests/test_fleet_telemetry_close.py": 3.3,
    "tests/test_formal_bench_tigerstyle_bounds.py": 1.9,
    "tests/test_formal_rootfs_and_packs.py": 1.5,
    "tests/test_fp2_hostile_replay.py": 61.7,
    "tests/test_fp2_packs.py": 106.1,
    "tests/test_freehand_harness.py": 0.1,
    "tests/test_frontier_eval_harness.py": 4.7,
    "tests/test_frontier_properties.py": 3.4,
    "tests/test_frontier_scorecard.py": 18.2,
    "tests/test_frontier_static.py": 3.0,
    "tests/test_gate_shards.py": 2.5,
    "tests/test_gateway_idempotency.py": 1.9,
    "tests/test_gateway_lease.py": 5.3,
    "tests/test_gateway_prefix_routing_control.py": 9.9,
    "tests/test_gpu_worker_isolation.py": 7.1,
    "tests/test_gym_eval.py": 70.2,
    "tests/test_gym_eval_card.py": 67.2,
    "tests/test_harness_grounding_runtime.py": 0.2,
    "tests/test_harness_policy_live_wiring.py": 48.4,
    "tests/test_harness_rsi.py": 11.9,
    "tests/test_harness_rsi_hard_eval.py": 58.3,
    "tests/test_harness_runtime_boundaries.py": 10.4,
    "tests/test_harness_tigerstyle_bounds.py": 1.4,
    "tests/test_harness_trajectories.py": 6.8,
    "tests/test_heldout_eval_packs.py": 17.6,
    "tests/test_hibernation_adapter.py": 0.7,
    "tests/test_hibernation_runtime.py": 11.1,
    "tests/test_host_pressure_scheduling.py": 0.1,
    "tests/test_host_telemetry.py": 0.1,
    "tests/test_hostile_sandbox.py": 5.8,
    "tests/test_hypothesis_ab_compiler.py": 3.6,
    "tests/test_indexer_bench.py": 41.9,
    "tests/test_inference_gateway.py": 0.1,
    "tests/test_inrun_trace_sharing.py": 12.0,
    "tests/test_interrogate.py": 0.3,
    "tests/test_itf_adapter_subreaper.py": 20.0,
    "tests/test_itf_cluster_coordinator.py": 48.4,
    "tests/test_itf_durable_recovery.py": 75.0,
    "tests/test_itf_fleet_runner.py": 2.1,
    "tests/test_itf_gateway_lease.py": 5.9,
    "tests/test_itf_gpu_slot_pool.py": 13.2,
    "tests/test_itf_harness_grounding.py": 27.5,
    "tests/test_itf_harness_turns.py": 12.6,
    "tests/test_itf_inference_gateway.py": 15.1,
    "tests/test_itf_jobticket.py": 22.0,
    "tests/test_itf_multi_host_witness_quorum.py": 3.3,
    "tests/test_itf_network_grants.py": 13.1,
    "tests/test_itf_portfolio.py": 110.0,
    "tests/test_itf_referee.py": 9.0,
    "tests/test_itf_replay.py": 1.4,
    "tests/test_itf_rlvr_env.py": 74.3,
    "tests/test_itf_sandbox_witness.py": 85.0,
    "tests/test_itf_snapshot_tiers.py": 57.9,
    "tests/test_itf_srps_harness_rsi.py": 9.7,
    "tests/test_itf_task_ownership.py": 5.4,
    "tests/test_itf_thin_storage.py": 1.3,
    "tests/test_itf_ticket_issuer_outbox.py": 27.4,
    "tests/test_itf_witness_pool.py": 1.8,
    "tests/test_jobticket_codec.py": 0.2,
    "tests/test_jobticket_e2e_crash.py": 1.0,
    "tests/test_jobticket_evidence.py": 7.4,
    "tests/test_jobticket_issuer.py": 2.2,
    "tests/test_jobticket_redemption.py": 0.1,
    "tests/test_kernel_bench.py": 3.6,
    "tests/test_kernel_endpoint_bounds_tiger24.py": 0.1,
    "tests/test_lane_check.py": 5.1,
    "tests/test_lean4_bench.py": 0.8,
    "tests/test_ledger_patch_audit.py": 9.8,
    "tests/test_ledger_stops.py": 5.5,
    "tests/test_ledger_transactions.py": 33.0,
    "tests/test_liquid_fuzzer.py": 53.8,
    "tests/test_live_agent.py": 0.1,
    "tests/test_live_agent_and_rlvr.py": 218.2,
    "tests/test_live_artifact_recovery.py": 2.9,
    "tests/test_live_cluster_integration.py": 11.9,
    "tests/test_live_gate_itf.py": 27.6,
    "tests/test_llm_turn_served_model.py": 126.1,
    "tests/test_loop2_gym_sweep.py": 9.3,
    "tests/test_loop2_readiness.py": 15.8,
    "tests/test_lora_recipe_lock.py": 191.2,
    "tests/test_loss_curve_bridge.py": 7.3,
    "tests/test_loss_curve_inbox.py": 0.2,
    "tests/test_loss_curve_ingestor.py": 0.3,
    "tests/test_map_elites.py": 0.7,
    "tests/test_map_elites_fleet.py": 4.4,
    "tests/test_mcp_airgap.py": 3.3,
    "tests/test_mcp_cli_tigerstyle_bounds.py": 0.4,
    "tests/test_mcp_join_cli.py": 9.2,
    "tests/test_mcp_server.py": 15.5,
    "tests/test_mcp_timed_identity.py": 9.2,
    "tests/test_metal_receipt.py": 4.9,
    "tests/test_mission_control_contract.py": 1.8,
    "tests/test_mission_pulse_export.py": 1.5,
    "tests/test_model_adapter_subreaper.py": 9.1,
    "tests/test_multiblock_planner.py": 4.8,
    "tests/test_network_pep.py": 0.4,
    "tests/test_openswarm_runner.py": 21.2,
    "tests/test_osint_arena.py": 7.0,
    "tests/test_oss_ticket_pack.py": 24.7,
    "tests/test_p0_consumer_receipt_support.py": 1.2,
    "tests/test_pack_spec.py": 0.1,
    "tests/test_paper_claim_verifier.py": 9.4,
    "tests/test_peer_review_attestation.py": 7.8,
    "tests/test_phase1_packager.py": 15.2,
    "tests/test_pilot_tickets.py": 0.8,
    "tests/test_pmu_agent_feedback_and_forensics.py": 9.4,
    "tests/test_pool_concurrency_audit.py": 12.6,
    "tests/test_portfolio_cli.py": 2.0,
    "tests/test_portfolio_daemon.py": 1.2,
    "tests/test_portfolio_registry.py": 9.3,
    "tests/test_portfolio_swarm_tigerstyle_bounds.py": 10.2,
    "tests/test_preemptible_resume.py": 4.6,
    "tests/test_public_exhibit_receipt_wiring.py": 7.5,
    "tests/test_public_mission_export.py": 7.7,
    "tests/test_public_receipts_20261231.py": 8.0,
    "tests/test_public_witness_receipt.py": 0.2,
    "tests/test_publication.py": 13.0,
    "tests/test_quint_specs.py": 0.1,
    "tests/test_reconcile_e2e.py": 11.9,
    "tests/test_redemption_delta.py": 4.6,
    "tests/test_redteam_p0_regression.py": 86.1,
    "tests/test_referee.py": 0.1,
    "tests/test_referee_cost.py": 8.4,
    "tests/test_referee_wiring.py": 1.2,
    "tests/test_reference_bench_admission.py": 56.5,
    "tests/test_reference_bench_cache.py": 1.6,
    "tests/test_relay_core.py": 0.1,
    "tests/test_relay_itf.py": 3.7,
    "tests/test_rep_isolation.py": 0.2,
    "tests/test_repair_loop.py": 1.5,
    "tests/test_replay_drift_audit.py": 6.3,
    "tests/test_replay_fp2_patches.py": 85.5,
    "tests/test_research_pub_verifier.py": 0.8,
    "tests/test_research_scrape_tickets.py": 32.8,
    "tests/test_rlvr_client_transport.py": 0.1,
    "tests/test_rlvr_distill.py": 12.8,
    "tests/test_rlvr_pilot.py": 16.8,
    "tests/test_rlvr_reward_binding.py": 0.1,
    "tests/test_rlvr_spot_gpu_bridge.py": 1.7,
    "tests/test_rlvr_tigerstyle_bounds.py": 0.9,
    "tests/test_rootfs_manifest.py": 1.1,
    "tests/test_rsi_budget_forecaster.py": 8.6,
    "tests/test_rsi_cluster_eval.py": 16.2,
    "tests/test_rsi_policy_archive.py": 0.3,
    "tests/test_rsi_policy_diff.py": 9.1,
    "tests/test_rsi_promotion_ledger.py": 3.6,
    "tests/test_rsi_proposer_diagnostics.py": 4.9,
    "tests/test_rsi_report.py": 1.9,
    "tests/test_rsi_rollback_guard.py": 8.4,
    "tests/test_rsi_tigerstyle_bounds.py": 1.6,
    "tests/test_run1_staging.py": 40.4,
    "tests/test_runner_late_results.py": 145.2,
    "tests/test_runner_takeover.py": 20.3,
    "tests/test_rust_perf_pack.py": 75.6,
    "tests/test_s5_control.py": 0.5,
    "tests/test_s5_engine.py": 26.1,
    "tests/test_s5_runtime_wiring.py": 8.0,
    "tests/test_sandbox_tigerstyle_bounds.py": 1.6,
    "tests/test_sandbox_witness.py": 96.3,
    "tests/test_scan_growth.py": 4.2,
    "tests/test_scan_lifetime.py": 2.1,
    "tests/test_science_tigerstyle_bounds.py": 0.2,
    "tests/test_scrub_multiline.py": 96.1,
    "tests/test_session_affinity.py": 0.5,
    "tests/test_sft_export.py": 11.8,
    "tests/test_signed_receipts.py": 47.3,
    "tests/test_smithers_sidecar.py": 48.8,
    "tests/test_smoke.py": 0.1,
    "tests/test_spec_lock.py": 2.1,
    "tests/test_speed_markers.py": 6.6,
    "tests/test_spot_gpu_bridge.py": 1.0,
    "tests/test_stale_patch.py": 51.7,
    "tests/test_storage_hygiene.py": 3.5,
    "tests/test_store_commit_cleanup.py": 0.6,
    "tests/test_stress_combined.py": 1.8,
    "tests/test_stress_gateway.py": 7.2,
    "tests/test_stress_sandboxes.py": 0.1,
    "tests/test_student_error_analysis.py": 16.6,
    "tests/test_swarm_ci_runner.py": 83.5,
    "tests/test_swarm_experiments.py": 16.6,
    "tests/test_swarm_merge_train.py": 6.0,
    "tests/test_task_board.py": 0.6,
    "tests/test_telemetry.py": 3.4,
    "tests/test_telemetry_publish_cli.py": 0.2,
    "tests/test_telemetry_support_tigerstyle_bounds.py": 0.4,
    "tests/test_telemetry_tigerstyle_bounds.py": 2.4,
    "tests/test_thin_storage.py": 11.8,
    "tests/test_ticket_agent.py": 105.9,
    "tests/test_ticket_checker.py": 75.3,
    "tests/test_ticket_recovery_regressions.py": 1.1,
    "tests/test_ticket_review_batch.py": 12.1,
    "tests/test_ticket_store.py": 2.4,
    "tests/test_ticket_swarm.py": 7.6,
    "tests/test_ticket_verifier.py": 7.8,
    "tests/test_ticket_wave_planner.py": 7.8,
    "tests/test_trace_bundle.py": 1.7,
    "tests/test_trace_evidence.py": 112.4,
    "tests/test_trace_harvester.py": 9.7,
    "tests/test_training_mission_contract.py": 2.2,
    "tests/test_triage_shadow.py": 1.3,
    "tests/test_turn0_brief.py": 2.4,
    "tests/test_turn_endpoint.py": 10.5,
    "tests/test_turn_endpoint_pack.py": 2.3,
    "tests/test_two_stage_witness.py": 80.0,
    "tests/test_vast_preflight.py": 0.9,
    "tests/test_wedge_preflight.py": 7.8,
    "tests/test_wg_peer_manager.py": 0.3,
    "tests/test_witness_admission.py": 43.3,
    "tests/test_witness_decision.py": 131.1,
    "tests/test_witness_lane.py": 3.6,
    "tests/test_witness_quorum_audit.py": 11.8,
    "tests/test_witness_verify_pack.py": 26.1,
    "tests/test_work_ticket.py": 1.4,
    "tests/test_worker_build_sha.py": 0.7,
    "tests/test_worker_daemon_pmu.py": 0.1,
    "tests/test_worker_ticket_enforce.py": 10.0,
    "tests/test_yukon_adapters_tigerstyle_bounds.py": 0.1,
    "tests/test_yukon_commit_golf.py": 18.3,
    "tests/test_yukon_consensus_fast.py": 10.9,
    "tests/test_yukon_proximity_prize.py": 1.1,
}

# Sanitized child environment. These constants mirror .smithers/child-env.ts
# exactly, so the smithers sidecar and the --no-smithers python-fallback run
# gate commands in the same environment. tests/test_smithers_sidecar.py
# asserts parity between the two.
ALLOWED_ENV_KEYS: tuple[str, ...] = (
    "PATH",
    "HOME",
    "USER",
    "LOGNAME",
    "SHELL",
    "LANG",
    "TZ",
    "TERM",
    "COLORTERM",
    "NO_COLOR",
    "FORCE_COLOR",
    "TMPDIR",
    "TEMP",
    "TMP",
    "VIRTUAL_ENV",
    "CI",
    "GITHUB_ACTIONS",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "REQUESTS_CA_BUNDLE",
    "CURL_CA_BUNDLE",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "NO_PROXY",
    "http_proxy",
    "https_proxy",
    "no_proxy",
    "LD_LIBRARY_PATH",
    "DYLD_LIBRARY_PATH",
    "SYSTEMROOT",
    "COMSPEC",
    "PATHEXT",
)
ALLOWED_ENV_PREFIXES: tuple[str, ...] = (
    "LC_",
    "UV_",
    "PYTHON",
    "PYTEST_",
    "RUFF_",
    "PYRIGHT_",
    "NODE_",
    "NPM_",
    "PNPM_",
    "PIP_",
    "CONDA_",
    "MYPY_",
    "SWARMLAB_",
    "XDG_",
)
EXCLUDED_ENV_KEYS: tuple[str, ...] = (
    "SWARMLAB_FLOWS_DIR",
    "SWARMLAB_GATE_TIMEOUT_SECONDS",
    "PYTEST_CURRENT_TEST",
    "PYTEST_XDIST_WORKER",
    "PYTEST_VERSION",
)
SENSITIVE_ENV_KEY_PATTERN = (
    "(^|_)(API_?KEYS?|ACCESS_?KEYS?|PRIVATE_?KEYS?|SECRETS?|TOKENS?|PASSWORDS?"
    "|PASSWD|CREDENTIALS?|AUTH|COOKIES?)(_|$)"
)
_SENSITIVE_ENV_KEY_RE = re.compile(SENSITIVE_ENV_KEY_PATTERN, re.IGNORECASE)

Orchestrator = Literal["smithers", "python-fallback"]
GateVerdict = Literal["PASSED", "FAILED", "INFRA_FAIL"]


class CommandResult(TypedDict, total=False):
    cmd: list[str]
    returncode: int
    timed_out: bool
    stdout: str
    stderr: str


class GateResult(TypedDict, total=False):
    gate: str
    verdict: GateVerdict
    ok: bool
    orchestrator: Orchestrator
    input_digest: str
    cache_hit: bool
    read_set_file_count: int
    error: str
    duration_seconds: float
    before_sha256: str
    after_sha256: str
    tree_clean: bool
    artifact_violations: list[str]
    commands: list[CommandResult]
    # Absent when a pytest command left no summary, so the number of skips is unknown.
    skipped_count: int
    skipped_tests: list[str]
    timestamp_utc: str


def _tree_digest() -> tuple[str, list[str]]:
    hasher = hashlib.sha256()
    violations: list[str] = []
    entries: list[Path] = []
    for fname in WATCHED_FILES:
        p = ROOT / fname
        if p.is_file():
            entries.append(p)
    for dname in WATCHED_DIRS:
        base = ROOT / dname
        if not base.is_dir():
            continue
        for p in sorted(base.rglob("*")):
            if any(part in FORBIDDEN_ARTIFACTS for part in p.parts) or p.suffix == ".pyc":
                violations.append(p.relative_to(ROOT).as_posix())
                continue
            if p.is_file():
                entries.append(p)
    for p in sorted(entries, key=lambda item: item.relative_to(ROOT).as_posix()):
        rel = p.relative_to(ROOT).as_posix()
        hasher.update(rel.encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(p.read_bytes())
        hasher.update(b"\0")
    return hasher.hexdigest(), sorted(set(violations))


def _gate_commands() -> dict[str, list[list[str]]]:
    return {
        "lint": [
            ["uv", "run", "--locked", "ruff", "check", "src", "tests", "scripts"],
            ["uv", "run", "--locked", "ruff", "format", "--check", "src", "tests", "scripts"],
        ],
        "types": [
            ["uv", "run", "--locked", "pyright"],
        ],
        "quint": [
            ["python3", "-B", "scripts/check_spec_drift.py"],
            ["uv", "run", "--locked", "pytest", "-s", QUINT_TEST],
        ],
        "test": [
            ["uv", "run", "--locked", "pytest"],
        ],
        # Never conditional on the script: a missing one must fail its gate, not drop it.
        "arch": [
            ["uv", "run", "--locked", "python3", "-B", "scripts/arch_lint.py"],
        ],
        "docs": [
            ["uv", "run", "--locked", "python3", "-B", "scripts/docs_check.py"],
        ],
        "locks": [
            ["uv", "run", "--locked", "python3", "-B", "scripts/spec_lock.py"],
        ],
    }


def _parse_shard(spec: str) -> tuple[int, int]:
    """Parse a 1-based ``i/n`` shard spec."""
    match = re.fullmatch(r"([0-9]+)/([0-9]+)", spec)
    if match is None:
        raise argparse.ArgumentTypeError(f"shard must look like 1/4, got {spec!r}")
    index, total = int(match[1]), int(match[2])
    if not 1 <= index <= total:
        raise argparse.ArgumentTypeError(f"shard index must be between 1 and n, got {spec!r}")
    return index, total


def _discover_test_files(root: Path = ROOT) -> list[str]:
    """Every file pytest collects from ``tests/`` (its default python_files patterns)."""
    base = root / "tests"
    found = {*base.rglob("test_*.py"), *base.rglob("*_test.py")}
    return sorted(p.relative_to(root).as_posix() for p in found if p.is_file())


def _partition_tests(files: list[str], total: int) -> list[list[str]]:
    """Spread unmeasured files first, then assign known files heaviest first to the lightest shard."""
    shards: list[list[str]] = [[] for _ in range(total)]
    loads = [0.0] * total
    # Spread unmeasured files evenly before fitting known costs around them.
    # Otherwise a gap between measured loads can absorb a whole batch of new tests.
    for name in sorted(files, key=lambda f: (f in TEST_SECONDS, -TEST_SECONDS.get(f, 0), f)):
        lightest = loads.index(min(loads))
        shards[lightest].append(name)
        loads[lightest] += TEST_SECONDS.get(name, DEFAULT_TEST_SECONDS)
    return [sorted(shard) for shard in shards]


def _shard_args(index: int, total: int) -> list[str]:
    """Extra pytest arguments that restrict the test gate to one shard."""
    files = _partition_tests(_discover_test_files(), total)[index - 1]
    if not files:
        # Without file arguments pytest would silently run the whole suite.
        raise ValueError(f"shard {index}/{total} has no test files")
    return [f"--junitxml=.runs/gates/junit-shard-{index}-of-{total}.xml", *files]


def _gate_timeout_seconds() -> float:
    raw = os.environ.get("SWARMLAB_GATE_TIMEOUT_SECONDS")
    if raw is None or not raw.strip():
        return DEFAULT_GATE_TIMEOUT_SECONDS
    try:
        parsed = float(raw)
    except ValueError:
        return DEFAULT_GATE_TIMEOUT_SECONDS
    return parsed if math.isfinite(parsed) and parsed > 0 else DEFAULT_GATE_TIMEOUT_SECONDS


def _is_allowed_env_key(key: str) -> bool:
    """Same rule order as isAllowedEnvKey in .smithers/child-env.ts."""
    if key in EXCLUDED_ENV_KEYS or _SENSITIVE_ENV_KEY_RE.search(key):
        return False
    if key in ALLOWED_ENV_KEYS:
        return True
    return key.startswith(ALLOWED_ENV_PREFIXES)


def _gate_env(source: dict[str, str] | None = None) -> dict[str, str]:
    """Sanitized allowlisted env for python-fallback gate commands."""
    parent = dict(os.environ) if source is None else source
    env = {key: value for key, value in sorted(parent.items()) if _is_allowed_env_key(key)}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["RUFF_CACHE_DIR"] = str(ROOT / ".build" / "ruff")
    env["UV_CACHE_DIR"] = parent.get("UV_CACHE_DIR") or str(ROOT / ".build" / "uv")
    return env


def _dirty_tree_result(
    name: str, orchestrator: Orchestrator, digest: str, violations: list[str]
) -> GateResult:
    return GateResult(
        gate=name,
        verdict="INFRA_FAIL",
        ok=False,
        orchestrator=orchestrator,
        cache_hit=False,
        error=f"Forbidden cache artifacts present before run: {violations[:5]}",
        before_sha256=digest,
    )


def _kill_process_group(pid: int, sig: int) -> None:
    if pid <= 0:
        return
    if os.name != "nt":
        try:
            os.killpg(pid, sig)
            return
        except ProcessLookupError:
            return
        except PermissionError:
            pass
        except OSError as exc:
            if exc.errno == errno.ESRCH:
                return
            raise
    try:
        os.kill(pid, sig)
    except ProcessLookupError:
        return
    except OSError as exc:
        if exc.errno == errno.ESRCH:
            return
        raise


class _Command(subprocess.Popen[str]):
    """``Popen`` that records ``LOST_STATUS`` where the original would report success.

    ``Popen`` turns ECHILD into exit code 0. It means that something else took the status, for
    example the kernel while SIGCHLD was ignored. ``communicate`` collects it through ``wait``.
    """

    terminating = False

    def __init__(self, args: list[str], **kwargs: Any) -> None:
        super().__init__(args, **kwargs)
        # Skip the extra interrupt grace period; we handle group teardown.
        self._sigint_wait_secs = 0

    def _reap_ready(self) -> None:
        pid, status = os.waitpid(self.pid, os.WNOHANG)
        if pid == self.pid:
            self.returncode = os.waitstatus_to_exitcode(status)

    def owns_group(self) -> bool:
        # Keep the leader waitable through escalation. Once reaped, its numeric
        # group ID may belong to another command, even if pipes are still open.
        if self.returncode is not None:
            return False
        if os.name != "nt":
            try:
                waitid = getattr(os, "waitid", None)
                if waitid is None:  # macOS before Python 3.13: probing can reap.
                    self._reap_ready()
                    return self.returncode is None
                waitid(os.P_PID, self.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
            except ChildProcessError:
                self.returncode = LOST_STATUS
                return False
        return True

    def wait(self, timeout: float | None = None) -> int:
        if os.name == "nt":
            return super().wait(timeout)
        end = None if timeout is None else time.monotonic() + timeout
        delay = 0.0005  # the same polling as Popen.wait
        waitid = getattr(os, "waitid", None)
        while self.returncode is None:
            try:
                if (
                    waitid is None
                    or waitid(os.P_PID, self.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None
                ):
                    if _cancel and not self.terminating:
                        raise Cancelled
                    self._reap_ready()
                    if self.returncode is not None:
                        break
            except ChildProcessError:
                self.returncode = LOST_STATUS
                break
            if end is not None and timeout is not None:
                remaining = end - time.monotonic()
                if remaining <= 0:
                    raise subprocess.TimeoutExpired(self.args, timeout)
                delay = min(delay, remaining)
            time.sleep(delay)
            delay = min(delay * 2, 0.05)
        return self.returncode


def _terminate_process_group(proc: _Command) -> tuple[str, str]:
    proc.terminating = True
    if proc.owns_group():
        _kill_process_group(proc.pid, signal.SIGTERM)
        time.sleep(0.15)
        if proc.owns_group():
            _kill_process_group(proc.pid, getattr(signal, "SIGKILL", signal.SIGTERM))
    try:
        return proc.communicate(timeout=1.0)
    except subprocess.TimeoutExpired:
        return "", ""
    finally:
        for pipe in (proc.stdin, proc.stdout, proc.stderr):
            if pipe is not None:
                with contextlib.suppress(BrokenPipeError):
                    pipe.close()
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=1.0)


class Cancelled(BaseException):
    """The run was interrupted. Not an ``Exception``, so no gate can report it as a result."""


# True once the run must stop. Commands poll it, and none starts afterwards. A plain bool, not
# an Event: the signal handler sets it, and could deadlock on the lock inside Event.set().
_cancel = False
# Commands whose process group is not yet known to be gone.
_active: set[_Command] = set()
_active_lock = threading.Lock()


@contextlib.contextmanager
def _cancel_on_signals() -> Generator[list[int]]:
    """Turn SIGINT and SIGTERM into ``Cancelled``. Yields a list that receives the signal.

    Commands run in their own sessions, so a terminal's Ctrl-C does not reach them. The
    handler only sets a flag: an exception raised from it could strike between starting a
    command and recording it.
    """
    global _cancel
    received: list[int] = []

    def on_signal(signum: int, _frame: FrameType | None) -> None:
        global _cancel
        # Only the first signal counts. Later ones must not interrupt the cleanup.
        if not received:
            received.append(signum)
            _cancel = True

    _cancel = False
    previous = {
        signum: signal.signal(signum, on_signal) for signum in (signal.SIGINT, signal.SIGTERM)
    }
    try:
        yield received
        if received:
            raise Cancelled
    finally:
        # Normally empty. Every worker has ended, so nothing else uses these processes.
        with _active_lock:
            left = list(_active)
            _active.clear()
        for proc in left:
            _terminate_process_group(proc)
        for signum, handler in previous.items():
            signal.signal(signum, signal.SIG_DFL if handler is None else handler)


def _sigchld_error() -> str | None:
    """Why child exit statuses cannot be trusted, or None. Never changes the disposition.

    If SIGCHLD is ignored or a handler reaps children, Popen can report 0 for a failed command.

    This is a point-in-time check, made at startup, before each launch and before a command's
    status is accepted. It cannot see a change that is undone between two checks, a later change
    by native code (getsignal reports only what Python knows), or a thread that reaps children.
    If one of those takes a command's status, ``_Command`` records it as lost.
    """
    sigchld = getattr(signal, "SIGCHLD", None)
    if sigchld is None or signal.getsignal(sigchld) is signal.SIG_DFL:
        return None
    return "SIGCHLD must be SIG_DFL to reliably collect gate exit statuses"


def _run_with_process_group_timeout(
    cmd: list[str],
    *,
    cwd: Path,
    env: dict[str, str] | None,
    timeout_seconds: float,
    stdin_input: str | None = None,
) -> tuple[int, str, str, bool]:
    """Run a command in its own process group.

    On failure, terminate the group only while its leader is still ours.
    A lost exit status raises RuntimeError.
    """
    with _active_lock:
        if _cancel:
            raise Cancelled
        # Not an OSError: callers would report that as a gate result or fall back.
        if (error := _sigchld_error()) is not None:
            raise RuntimeError(error)
        proc = _Command(
            cmd,
            cwd=cwd,
            env=env,
            stdin=subprocess.PIPE if stdin_input is not None else subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=(os.name != "nt"),
        )
        _active.add(proc)
    deadline = time.monotonic() + max(0.001, timeout_seconds)
    try:
        while True:
            remaining = deadline - time.monotonic()
            try:
                stdout_text, stderr_text = proc.communicate(
                    input=stdin_input,
                    timeout=max(0.001, min(remaining, CANCEL_POLL_SECONDS)),
                )
                # Late cancellation still wins, but after waitpid reaps the leader
                # we deliberately leave any descendants alone: the group ID can be reused.
                if _cancel:
                    raise Cancelled
                # A change during the wait may have lost the status, so do not report it.
                if (error := _sigchld_error()) is not None:
                    raise RuntimeError(error)
                if proc.returncode == LOST_STATUS:
                    raise RuntimeError(f"exit status of {cmd[0]!r} was lost")
                return proc.returncode, stdout_text, stderr_text, False
            except subprocess.TimeoutExpired:
                # The next call resumes without losing output. Input may be passed only once.
                stdin_input = None
            if _cancel:
                raise Cancelled
            if time.monotonic() >= deadline:
                stdout_text, stderr_text = _terminate_process_group(proc)
                return 124, stdout_text, stderr_text, True
    except BaseException:
        _terminate_process_group(proc)
        raise
    finally:
        with _active_lock:
            _active.discard(proc)


def _run_gate(
    name: str, cmds: list[list[str]], timeout_seconds: float, tree: str | None = None
) -> GateResult:
    """Run one gate. With ``tree``, the caller checks the source tree and this is its digest."""

    def digest() -> tuple[str, list[str]]:
        return _tree_digest() if tree is None else (tree, [])

    before_hash, before_violations = digest()
    if before_violations:
        return _dirty_tree_result(name, "python-fallback", before_hash, before_violations)

    if not cmds:
        return GateResult(
            gate=name,
            verdict="INFRA_FAIL",
            ok=False,
            orchestrator="python-fallback",
            cache_hit=False,
            error="Gate has no commands declared (fail-closed)",
            before_sha256=before_hash,
            after_sha256=before_hash,
            tree_clean=True,
            artifact_violations=[],
            commands=[],
            timestamp_utc=datetime.now(UTC).isoformat(),
        )

    env = _gate_env()

    t0 = time.monotonic()
    deadline = t0 + timeout_seconds
    cmd_results: list[CommandResult] = []
    verdict: GateVerdict = "PASSED"
    error_msg = ""
    for cmd in cmds:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            cmd_results.append(
                CommandResult(
                    cmd=cmd,
                    returncode=124,
                    timed_out=True,
                    stdout="",
                    stderr=f"Gate exceeded hard wall-clock deadline ({timeout_seconds}s)",
                )
            )
            verdict = "INFRA_FAIL"
            error_msg = f"Gate exceeded hard wall-clock deadline ({timeout_seconds}s)"
            break
        try:
            returncode, stdout_text, stderr_text, timed_out = _run_with_process_group_timeout(
                cmd,
                cwd=ROOT,
                env=env,
                timeout_seconds=remaining,
            )
        except OSError as exc:
            cmd_results.append(
                CommandResult(
                    cmd=cmd,
                    returncode=127,
                    stdout="",
                    stderr=str(exc),
                )
            )
            verdict = "INFRA_FAIL"
            error_msg = f"Failed to execute gate command: {exc}"
            break

        if timed_out:
            cmd_results.append(
                CommandResult(
                    cmd=cmd,
                    returncode=124,
                    timed_out=True,
                    stdout=stdout_text,
                    stderr=stderr_text,
                )
            )
            verdict = "INFRA_FAIL"
            error_msg = f"Gate exceeded hard wall-clock deadline ({timeout_seconds}s)"
            break

        cmd_results.append(
            CommandResult(
                cmd=cmd,
                returncode=returncode,
                stdout=stdout_text,
                stderr=stderr_text,
            )
        )
        if returncode != 0:
            verdict = "FAILED"
            break
    duration = round(time.monotonic() - t0, 3)

    after_hash, after_violations = digest()
    tree_clean = before_hash == after_hash and not after_violations
    if not tree_clean and verdict != "INFRA_FAIL":
        verdict = "INFRA_FAIL"
    ok = verdict == "PASSED"

    result = GateResult(
        gate=name,
        verdict=verdict,
        ok=ok,
        orchestrator="python-fallback",
        cache_hit=False,
        duration_seconds=duration,
        before_sha256=before_hash,
        after_sha256=after_hash,
        tree_clean=tree_clean,
        artifact_violations=after_violations,
        commands=cmd_results,
        timestamp_utc=datetime.now(UTC).isoformat(),
    )
    if error_msg:
        result["error"] = error_msg
    return result


def _merge_shards(parts: list[GateResult]) -> GateResult:
    """One result for the test gate. The worst shard decides."""
    worst = max(parts, key=lambda part: VALID_VERDICTS.index(part.get("verdict", "INFRA_FAIL")))
    merged = worst.copy()
    merged["commands"] = [command for part in parts for command in part.get("commands", [])]
    merged["duration_seconds"] = max(part.get("duration_seconds", 0.0) for part in parts)
    return merged


_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
_PYTEST_STATUS_TOKEN = r"passed|failed|skipped|xfailed|xpassed|errors?|warnings?|deselected|reruns?"
_PYTEST_COUNT_EXPR = rf"[0-9]+ (?:{_PYTEST_STATUS_TOKEN})"
_PYTEST_DURATION_EXPR = (
    r"(?:[0-9]+h )?(?:[0-9]+m )?[0-9]+(?:\.[0-9]+)?s"
    r"(?: \((?:[0-9]+ days?, )?[0-9]+:[0-9]{2}:[0-9]{2}\))?"
)
_PYTEST_TOTALS_LINE_RE = re.compile(
    rf"^(?:(?P<bar>=+) )?(?P<counts>no tests ran|{_PYTEST_COUNT_EXPR}(?:, {_PYTEST_COUNT_EXPR})*)"
    rf" in {_PYTEST_DURATION_EXPR}(?(bar) =+)$"
)
_SKIPPED_LINE_RE = re.compile(r"^SKIPPED \[([0-9]+)\] (.+)$", re.MULTILINE)


def _is_str_list(raw: object) -> bool:
    return isinstance(raw, list) and all(isinstance(part, str) for part in cast(list[object], raw))


def _valid_commands(raw: object) -> bool:
    if not isinstance(raw, list):
        return False
    for entry in cast(list[object], raw):
        if not isinstance(entry, dict):
            return False
        cmd_dict = cast(dict[str, object], entry)
        if (
            not _is_str_list(cmd_dict.get("cmd"))
            or not isinstance(cmd_dict.get("stdout"), str)
            or not isinstance(cmd_dict.get("stderr", ""), str)
        ):
            return False
    return True


def _parse_pytest_skips(stdout: str) -> tuple[int, list[str]] | None:
    """Skip count and ``[n] path:line: reason`` entries, or None without a terminal totals line.

    This reads the output and not the JUnit file, which an unsharded run does not write and a
    cached run does not refresh. Pytest folds skips that share a location and a reason.
    """
    # Captured output may contain earlier totals. Only trust the final nonblank line.
    prefix, _, last_line = _ANSI_RE.sub("", stdout).rstrip().rpartition("\n")
    totals = _PYTEST_TOTALS_LINE_RE.fullmatch(last_line.strip())
    if totals is None:
        return None
    match = re.search(r"\b([0-9]+) skipped\b", totals["counts"])
    if match is None:
        return 0, []
    _, sep, report = prefix.rpartition(" short test summary info ")
    entries = [f"[{n}] {where}" for n, where in _SKIPPED_LINE_RE.findall(report)] if sep else []
    return int(match[1]), entries


def _record_skips(result: GateResult) -> None:
    """Add the skip fields to a gate that ran pytest. Never changes the verdict."""
    if not _valid_commands(result.get("commands")):
        return
    outputs = [
        c.get("stdout", "") for c in result.get("commands", []) if "pytest" in c.get("cmd", [])
    ]
    parsed = [_parse_pytest_skips(stdout) for stdout in outputs]
    known = [skips for skips in parsed if skips is not None]
    if not known or len(known) != len(parsed):
        return
    result["skipped_count"] = sum(count for count, _ in known)
    result["skipped_tests"] = [entry for _, entries in known for entry in entries]


def _skip_summary(result: GateResult) -> str | None:
    """One line with the skips per test file, or None if nothing was skipped."""
    count = result.get("skipped_count", 0)
    if not count:
        return None
    per_file: dict[str, int] = {}
    for entry in result.get("skipped_tests", []):
        if (match := re.match(r"\[([0-9]+)\] (.+?)(?::[0-9]+)?(?:: |:$|$)", entry)) is not None:
            per_file[match[2]] = per_file.get(match[2], 0) + int(match[1])
    files = ", ".join(f"{name} ({n})" for name, n in sorted(per_file.items()))
    return f"  skipped: {count}" + (f" in {files}" if files else "")


def _run_gates_parallel(
    targets: list[str], gates: dict[str, list[list[str]]], timeout_seconds: float, jobs: int
) -> list[GateResult]:
    """Run gates and test shards ``jobs`` at a time, with one tree check around all of them.

    A shard that fails is run again alone. If it then passes, the load broke it: that is an
    INFRA_FAIL, neither a pass nor a real failure.
    """
    global _cancel
    before_hash, before_violations = _tree_digest()
    if before_violations:
        return [
            _dirty_tree_result(name, "python-fallback", before_hash, before_violations)
            for name in targets
        ]
    units = [(name, gates[name]) for name in targets if name != "test"]
    if "test" in targets:
        # More shards than jobs, so the long gates do not leave a worker idle at the end.
        total = min(2 * jobs, len(_discover_test_files())) or 1
        (command,) = gates["test"]
        units += [("test", [[*command, *_shard_args(i + 1, total)]]) for i in range(total)]
    pool = ThreadPoolExecutor(jobs)
    try:
        futures = [
            pool.submit(_run_gate, name, cmds, timeout_seconds, before_hash) for name, cmds in units
        ]
        results = [future.result() for future in futures]
    except BaseException:
        _cancel = True
        raise
    finally:
        # On success nothing is queued. Otherwise each worker first terminates its command.
        pool.shutdown(wait=True, cancel_futures=True)

    for index, (name, cmds) in enumerate(units):
        if name != "test" or results[index].get("verdict") != "FAILED":
            continue
        alone = _run_gate(name, cmds, timeout_seconds, before_hash)
        if alone.get("verdict") == "PASSED":
            alone = results[index].copy()
            alone["verdict"] = "INFRA_FAIL"
            alone["error"] = "Shard failed beside other gates but passed alone"
        results[index] = alone

    shards = [result for (name, _), result in zip(units, results, strict=True) if name == "test"]
    by_name = {name: result for (name, _), result in zip(units, results, strict=True)}
    if shards:
        by_name["test"] = _merge_shards(shards)
    after_hash, after_violations = _tree_digest()
    if before_hash != after_hash or after_violations:
        for result in by_name.values():
            result["verdict"] = "INFRA_FAIL"
            result["ok"] = False
            result["tree_clean"] = False
            result["after_sha256"] = after_hash
            result["artifact_violations"] = after_violations
    return [by_name[name] for name in targets]


def _smithers_available() -> bool:
    modules = SIDECAR / "node_modules" / "@smthrs"
    return (
        shutil.which("node") is not None
        and (SIDECAR / "gate-runner.ts").is_file()
        and (modules / "step-cache").exists()
        and (modules / "targets").exists()
    )


def _flows_dir() -> Path:
    override = os.environ.get("SWARMLAB_FLOWS_DIR")
    return Path(override).resolve() if override else ROOT / ".flows"


def _venv_python_version(timeout_seconds: float) -> str | None:
    """Resolve the gate interpreter before lookup, never the launcher's Python."""
    env = _gate_env()
    if not (ROOT / "uv.lock").is_file():
        return None
    # Explicit interpreter requests can cause uv to replace an existing environment.
    cfg = ROOT / env.get("UV_PROJECT_ENVIRONMENT", ".venv") / "pyvenv.cfg"
    if not env.get("UV_PYTHON") and not (ROOT / ".python-version").exists():
        try:
            for line in cfg.read_text(encoding="utf-8").splitlines():
                key, _, value = line.partition("=")
                if key.strip() in ("version_info", "version") and re.fullmatch(
                    r"\d+\.\d+\.\d+", value.strip()
                ):
                    return value.strip()
        except (OSError, UnicodeError):
            pass

    # On a fresh checkout let the same locked invocation provision the project.
    probe = "import platform; print(platform.python_version())"
    try:
        code, stdout, _, timed_out = _run_with_process_group_timeout(
            ["uv", "run", "--locked", "python", "-B", "-c", probe],
            cwd=ROOT,
            env=env,
            timeout_seconds=timeout_seconds,
        )
    except OSError:
        return None
    if timed_out or code or not re.fullmatch(r"\d+\.\d+\.\d+", stdout.strip()):
        return None
    return stdout.strip()


def _parse_runner_gates(stdout: str, targets: list[str]) -> list[GateResult] | None:
    """Validate the sidecar response. None means it cannot be trusted as a result."""
    if not targets:
        return None
    try:
        parsed: object = json.loads(stdout)
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, dict):
        return None
    parsed_dict = cast(dict[str, object], parsed)
    raw_expected = parsed_dict.get("expected_targets")
    if raw_expected != targets:
        return None
    raw_gates = parsed_dict.get("gates")
    if not isinstance(raw_gates, list):
        return None
    items = cast(list[object], raw_gates)
    if len(items) != len(targets):
        return None
    results: list[GateResult] = []
    for name, item in zip(targets, items, strict=True):
        if not isinstance(item, dict):
            return None
        gate = cast(dict[str, object], item)
        verdict = gate.get("verdict")
        if (
            gate.get("gate") != name
            or verdict not in VALID_VERDICTS
            or not isinstance(gate.get("ok"), bool)
            or gate.get("ok") != (verdict == "PASSED")
            or not isinstance(gate.get("cache_hit"), bool)
            or not isinstance(gate.get("input_digest"), str)
            or not _valid_commands(gate.get("commands"))
        ):
            return None
        result = cast(GateResult, gate)
        result["orchestrator"] = "smithers"
        results.append(result)
    return results


def _evaluate_expected_targets(
    expected_targets: list[str],
    results: list[GateResult],
) -> tuple[bool, list[GateResult]]:
    """Fail-closed per-target aggregation: every expected target must explicitly PASSED.

    Any expected target missing or duplicated resolves to INFRA_FAIL by construction.
    An empty expected_targets manifest always fails closed.
    """
    if not expected_targets:
        return False, results
    by_name: dict[str, list[GateResult]] = {}
    for item in results:
        gate_name = item.get("gate", "")
        by_name.setdefault(gate_name, []).append(item)

    normalized: list[GateResult] = []
    all_passed = True
    for target in expected_targets:
        matches = by_name.get(target, [])
        if len(matches) != 1:
            all_passed = False
            normalized.append(
                GateResult(
                    gate=target,
                    verdict="INFRA_FAIL",
                    ok=False,
                    orchestrator="python-fallback",
                    cache_hit=False,
                    error=(
                        f"Missing expected target result for {target!r}"
                        if not matches
                        else f"Duplicate target results ({len(matches)}) for {target!r}"
                    ),
                    timestamp_utc=datetime.now(UTC).isoformat(),
                )
            )
            continue
        entry = matches[0]
        verdict = entry.get("verdict")
        if verdict not in VALID_VERDICTS:
            entry["verdict"] = "INFRA_FAIL"
            entry["ok"] = False
            entry["error"] = f"Invalid or missing typed verdict: {verdict!r}"
            all_passed = False
        elif verdict != "PASSED" or entry.get("ok") is not True:
            entry["ok"] = False
            all_passed = False
        normalized.append(entry)

    return all_passed, normalized


def _run_gates_smithers(
    targets: list[str],
    gates: dict[str, list[list[str]]],
    timeout_seconds: float,
) -> tuple[list[GateResult] | None, str]:
    """Run gates through the sidecar.

    Returns (results, ""), or (None, reason) when the sidecar itself failed and
    the caller must fall back to running every gate directly.
    """
    before_hash, before_violations = _tree_digest()
    if before_violations:
        dirty = [
            _dirty_tree_result(name, "smithers", before_hash, before_violations) for name in targets
        ]
        return dirty, ""

    python_version = _venv_python_version(timeout_seconds)
    timeout_ms = max(1, int(timeout_seconds * 1000))
    request = {
        "root": str(ROOT),
        "flows_dir": str(_flows_dir()),
        "python_version": python_version or "",
        "timeout_ms": timeout_ms,
        "gates": [{"name": name, "commands": gates[name]} for name in targets],
    }
    overall_timeout = max(5.0, timeout_seconds * max(1, len(targets)) + 15.0)
    try:
        returncode, stdout_text, stderr_text, timed_out = _run_with_process_group_timeout(
            ["node", str(SIDECAR / "gate-runner.ts")],
            cwd=ROOT,
            env=None,
            timeout_seconds=overall_timeout,
            stdin_input=json.dumps(request),
        )
    except OSError as exc:
        return None, f"could not start node: {exc}"
    if timed_out:
        return None, f"gate-runner exceeded overall wall-clock cap ({overall_timeout}s)"
    if returncode not in RUNNER_COMPLETED:
        detail = stderr_text.strip().splitlines()[-1:] or ["no stderr"]
        return None, f"gate-runner exited {returncode}: {detail[0]}"
    results = _parse_runner_gates(stdout_text, targets)
    if results is None:
        return None, "gate-runner returned an unexpected response"

    # Independent of the sidecar's own per-gate check: the tree must be unchanged.
    after_hash, after_violations = _tree_digest()
    if before_hash != after_hash or after_violations:
        for result in results:
            result["verdict"] = "INFRA_FAIL"
            result["ok"] = False
            result["tree_clean"] = False
            result["after_sha256"] = after_hash
            result["artifact_violations"] = after_violations
    return results, ""


def main(argv: list[str] | None = None) -> int:
    gates = _gate_commands()
    parser = argparse.ArgumentParser(description="Run deterministic SwarmLab gates with receipts.")
    parser.add_argument(
        "target",
        nargs="?",
        default="all",
        choices=["all", "static", *gates.keys()],
        help="Gate target to run (default: all). 'static' is every gate except 'test'.",
    )
    parser.add_argument(
        "--shard",
        type=_parse_shard,
        metavar="I/N",
        help="With target 'test', run only shard I of N. The Quint simulation is left to "
        "the quint gate, as in 'all'.",
    )
    parser.add_argument(
        "--no-smithers",
        action="store_true",
        help="Run every gate directly in Python, without the .smithers step cache.",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=1,
        metavar="N",
        help="Run up to N gates and test shards at once (default: 1). More than one implies "
        "--no-smithers.",
    )
    args = parser.parse_args(argv)
    jobs = cast(int, args.jobs)
    if not 1 <= jobs <= MAX_JOBS:
        parser.error(f"--jobs must be 1..{MAX_JOBS}")

    shard = cast(tuple[int, int] | None, args.shard)
    if shard is not None and args.target != "test":
        parser.error("--shard requires target 'test'")
    if shard is not None and jobs > 1:
        parser.error("--shard and --jobs cannot be combined")

    if args.target == "all":
        targets = list(gates.keys())
    elif args.target == "static":
        targets = [name for name in gates if name != "test"]
    else:
        targets = [args.target]
    if "test" in targets and ("quint" in targets or shard is not None):
        gates["test"][0].append(f"--deselect={QUINT_TEST}")
    if shard is not None:
        try:
            gates["test"][0].extend(_shard_args(*shard))
        except ValueError as exc:
            parser.error(str(exc))
    if (sigchld_error := _sigchld_error()) is not None:
        parser.error(sigchld_error)
    timeout_seconds = _gate_timeout_seconds()
    receipt_dir = ROOT / ".runs" / "gates"
    receipt_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic()
    summary: list[GateResult] | None = None
    smithers_error = ""
    orchestrator: Orchestrator = "smithers"
    received: list[int] = []
    try:
        with _cancel_on_signals() as received:
            if jobs == 1 and not args.no_smithers and _smithers_available():
                summary, smithers_error = _run_gates_smithers(targets, gates, timeout_seconds)
                if summary is None:
                    print(
                        f"smithers sidecar unavailable, running in Python: {smithers_error}",
                        file=sys.stderr,
                    )
            if summary is None:
                orchestrator = "python-fallback"
                if jobs > 1:
                    summary = _run_gates_parallel(targets, gates, timeout_seconds, jobs)
                else:
                    summary = [_run_gate(name, gates[name], timeout_seconds) for name in targets]
    except Cancelled:
        print(f"stopped by signal {received[0]}, no receipt written", file=sys.stderr)
        return 128 + received[0]
    total_seconds = round(time.monotonic() - t0, 3)

    all_ok, summary = _evaluate_expected_targets(targets, summary)
    for result in summary:
        verdict = result.get("verdict", "INFRA_FAIL")
        is_ok = verdict == "PASSED" and result.get("ok") is True
        cached = " [cached]" if result.get("cache_hit", False) else ""
        name = result.get("gate", "?")
        print(f"[gate:{name}] {verdict} ({result.get('duration_seconds', 0.0)}s){cached}")
        _record_skips(result)
        if (skips := _skip_summary(result)) is not None:
            print(skips)
        if not is_ok:
            if "error" in result:
                print(f"  error: {result['error']}")
            if not result.get("tree_clean", True):
                print(
                    f"  tree mutated or bytecode left behind: violations={result.get('artifact_violations')}"
                )
            if not _valid_commands(result.get("commands")):
                continue
            for c in result.get("commands", []):
                if c.get("returncode", 1) != 0:
                    print(f"  cmd failed ({c.get('returncode')}): {' '.join(c.get('cmd', []))}")
                    stdout_str = c.get("stdout", "")
                    if stdout_str:
                        print(stdout_str.rstrip())
                    stderr_str = c.get("stderr", "")
                    if stderr_str:
                        print(stderr_str.rstrip())
    print(f"orchestrator: {orchestrator} (total {total_seconds}s)")

    # Microseconds keep sub-second cached runs from overwriting each other's receipts.
    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    receipt_path = receipt_dir / f"receipt-{ts}-{args.target}.json"
    receipt: dict[str, object] = {
        "ok": all_ok,
        "orchestrator": orchestrator,
        "expected_targets": targets,
        "total_seconds": total_seconds,
        "gates": summary,
    }
    if smithers_error:
        receipt["smithers_error"] = smithers_error
    receipt_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"receipt: {receipt_path.relative_to(ROOT)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
