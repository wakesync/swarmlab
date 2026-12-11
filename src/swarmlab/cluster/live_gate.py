"""Concrete :class:`~swarmlab.harness.live_agent.SubmissionGate` for live cluster agents.

The live agent (Layer 1B) cannot import the sandbox layer, so this Layer 2
module binds the real ``patch_guard`` and Surface B/C ``anti_vacuity`` checks
into the gate protocol the agent and the RLVR environment server require.

Gate order matches the local Witness:

1. ``inspect_unified_diff`` against ``allowed_paths``, ``frozen_paths`` and the
   verifier command targets. Any violation is ``REJECTED_HOSTILE``.
2. ``check_static_anti_vacuity`` on the patch when a policy is configured. Any
   violation is ``REJECTED_VACUOUS``.

Both run before the patch is sent to ``POST /v1/verify``. After a passing
verifier run, :meth:`PatchGuardGate.check_verifier_output` enforces expected
target verdicts and the agent replays each Surface C hostile command on a fresh
Witness microVM.
"""

from __future__ import annotations

import os
import shlex
from dataclasses import dataclass

from swarmlab.contracts import ProblemSpec, Verdict
from swarmlab.harness.live_agent import GateDecision
from swarmlab.sandbox.anti_vacuity import (
    AntiVacuityConfig,
    check_static_anti_vacuity,
    evaluate_expected_targets,
    parse_target_verdicts,
)
from swarmlab.sandbox.openswarm import scrub_credentials
from swarmlab.sandbox.patch_guard import inspect_unified_diff

__all__ = ["PatchGuardGate", "verifier_command_targets"]


def verifier_command_targets(problem: ProblemSpec) -> tuple[str, ...]:
    """Paths named by the verifier argv, frozen exactly like the local Witness does."""
    return tuple(os.path.normpath(arg.split("=", 1)[-1]) for arg in problem.verifier.command)


@dataclass(frozen=True)
class PatchGuardGate:
    """Static patch guard plus optional anti-vacuity policy for one problem family."""

    anti_vacuity: AntiVacuityConfig | None = None
    max_patch_bytes: int = 1_048_576

    @property
    def hostile_commands(self) -> tuple[str, ...]:
        if self.anti_vacuity is None:
            return ()
        return tuple(shlex.join(command) for command in self.anti_vacuity.hostile_commands)

    def inspect(self, problem: ProblemSpec, patch_diff: str) -> GateDecision:
        guard = inspect_unified_diff(
            patch_diff,
            problem.allowed_paths,
            problem.frozen_paths,
            self.max_patch_bytes,
            verifier_targets=verifier_command_targets(problem),
        )
        if not guard.ok:
            return GateDecision(
                ok=False,
                verdict=Verdict.REJECTED_HOSTILE,
                reason="patch guard: " + (guard.reason or "rejected"),
                touched_paths=guard.touched_paths,
            )
        if self.anti_vacuity is not None:
            report = check_static_anti_vacuity(patch_diff, self.anti_vacuity)
            if not report.ok:
                return GateDecision(
                    ok=False,
                    verdict=Verdict.REJECTED_VACUOUS,
                    reason="anti-vacuity: " + scrub_credentials(report.diagnostics),
                    touched_paths=guard.touched_paths,
                )
        return GateDecision(ok=True, touched_paths=guard.touched_paths)

    def check_verifier_output(self, stdout: str) -> str | None:
        if self.anti_vacuity is None or not self.anti_vacuity.expected_targets:
            return None
        ok, reasons = evaluate_expected_targets(
            self.anti_vacuity.expected_targets, parse_target_verdicts(stdout)
        )
        return None if ok else "; ".join(reasons)
