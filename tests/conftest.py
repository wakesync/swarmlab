"""Speed markers for a quick local subset (audit E-08).

Every collected test gets exactly one of two markers:

- ``slow``: Firecracker lifecycle, real worker daemons, Quint simulation,
  Smithers sidecar, and individual tests measured at roughly half a second or
  more (subprocess reaping, wall-clock deadlines, loopback HTTP servers).
- ``fast``: everything else (pure offline unit, property and contract tests).

Run the quick subset with ``uv run --locked pytest -m fast``. The full suite
(``scripts/gate.py all`` / ``gate.py test``) still runs every test with no
marker filter; these markers only add a selection option.

A test can opt in explicitly with ``@pytest.mark.slow``. Classification here is
by module or node-id prefix so other lanes' test files need no edits.
"""

from __future__ import annotations

import pytest

# Whole modules dominated by VM lifecycle, real daemons, formal model
# simulation or sidecar process startup.
SLOW_MODULES = frozenset(
    {
        "test_asr_turn_taking_standalone.py",
        "test_asr_turn_taking_transfer.py",
        "test_firecracker_cluster.py",
        "test_live_agent_and_rlvr.py",
        "test_live_cluster_integration.py",
        "test_quint_specs.py",
        "test_smithers_sidecar.py",
    }
)

# Individual tests (node-id prefixes, parametrizations included) measured at
# roughly 0.5s or more on the reference host.
SLOW_TESTS = (
    "test_anti_vacuity.py::test_hostile_mutant_timeout_fails_closed",
    "test_arch_lint.py::test_repo_architecture_and_public_hygiene",
    "test_arena_benchmark.py::test_arena_beats_single_shot_anti_sybil_and_scrubs_grafts",
    "test_arena_benchmark.py::test_run_arena_benchmark_script_cli",
    "test_cluster_runtime.py::test_gateway_",
    "test_cluster_runtime.py::test_inference_gateway_",
    "test_dashboard.py::test_inbound_socket_timeout_closes_stalled_request",
    "test_dashboard.py::test_proxy_",
    "test_eval_client.py::test_connect_fallback",
    "test_eval_client.py::test_emitted_host_header",
    "test_eval_client.py::test_real_transport_no_proxy_redirect_or_oversized_response",
    "test_eval_client.py::test_total_deadline_on_trickling_body",
    "test_flashprove_adapter.py::test_rejects_whitespace_and_case_trust_label_bypasses",
    "test_frontier_properties.py::",
    "test_frontier_static.py::test_atomic_publish_never_exposes_absent_output",
    "test_gateway_idempotency.py::",
    "test_harness_trajectories.py::test_caller_ignoring_sigchld_never_masks_failures_as_success",
    "test_harness_trajectories.py::test_external_command_",
    "test_osint_arena.py::TestSafeEgressClientAndReceipts::",
    "test_preemptible_resume.py::test_cold_resume_round_barriers_and_worker_drop",
    "test_preemptible_resume.py::test_large_round_recovery_is_incremental",
    "test_rlvr_pilot.py::test_run_rlvr_pilot_cli_end_to_end_prepare_train_evaluate",
    "test_sandbox_witness.py::test_replay",
    "test_task_board.py::test_concurrent_claim_and_release_never_corrupts_task",
    "test_telemetry.py::test_property_flush_byte_identical",
)


def is_slow(nodeid: str) -> bool:
    """Classify one pytest node id (``tests/<module>::<name>[params]``)."""
    relative = nodeid.removeprefix("tests/")
    module = relative.split("::", 1)[0]
    return module in SLOW_MODULES or relative.startswith(SLOW_TESTS)


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Give every item exactly one speed marker; an explicit ``slow`` or ``fast`` mark wins."""
    for item in items:
        if item.get_closest_marker("slow") or item.get_closest_marker("fast"):
            continue
        item.add_marker(pytest.mark.slow if is_slow(item.nodeid) else pytest.mark.fast)
