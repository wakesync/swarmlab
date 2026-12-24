"""Typed fleet-to-SwarmEvent projection so DVR playback sees what the fleet did.

``FleetRunner`` and ``LiveMicroVMAgent`` emit free-form ``(kind, payload)``
pairs. The DVR fold (:mod:`swarmlab.telemetry.flusher`) and the public
summary projection (:mod:`swarmlab.telemetry.scrubber`) only understand the
SwarmEvent v1 vocabulary: envelope ``vm_id`` / ``agent_id`` / ``cohort``,
VM ``state`` values, frontier ``value`` + ``step``, run ``started`` /
``finished`` phases, and board ``tag`` values. This module is the single
place that translates one into the other, so the private event database and
the public bundle stay semantically aligned.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from typing import cast

from swarmlab.contracts.board import board_read_event
from swarmlab.harness.live_agent import (
    HostTelemetrySummary,
    host_telemetry_compact,
    parse_host_telemetry,
)
from swarmlab.telemetry.schema import EventKind, LegRecord

from .board import BoardPost

__all__ = [
    "FLEET_EVENT_KINDS",
    "board_post_event",
    "board_read_event",
    "episode_vm_id",
    "frontier_event",
    "host_telemetry_payload",
    "leg_table",
    "project_fleet_payload",
]

FLEET_EVENT_KINDS: dict[str, EventKind] = {
    "leg.completed": EventKind.LEG_COMPLETED,
    "vm.session": EventKind.VM_LIFECYCLE,
    "vm.lifecycle": EventKind.VM_LIFECYCLE,
    "llm.turn": EventKind.LLM_TURN,
    "tool.exec": EventKind.TOOL_EXEC,
    # A Witness start notification is not a verdict: keep it out of ORACLE_VERDICT
    # so DVR consumers never read a start as an outcome.
    "oracle.started": EventKind.METRIC_SAMPLE,
    "oracle.verdict": EventKind.ORACLE_VERDICT,
    # Tier 1 Witness screening, global admission timing, and plateau referee events
    # are operational signals, never Witness oracle verdicts.
    "witness.screen": EventKind.METRIC_SAMPLE,
    "witness.admission": EventKind.METRIC_SAMPLE,
    "witness.saved": EventKind.METRIC_SAMPLE,
    "referee.verdict": EventKind.METRIC_SAMPLE,
    "referee.error": EventKind.METRIC_SAMPLE,
    # MAP-Elites branched frontier telemetry (operational archive signals,
    # never Witness oracle verdicts).
    "niche.selected": EventKind.METRIC_SAMPLE,
    "niche.inserted": EventKind.METRIC_SAMPLE,
    "niche.updated": EventKind.METRIC_SAMPLE,
    "niche.error": EventKind.METRIC_SAMPLE,
    "frontier.update": EventKind.FRONTIER_UPDATE,
    "run.lifecycle": EventKind.RUN_LIFECYCLE,
    "metric.sample": EventKind.METRIC_SAMPLE,
    "board.post": EventKind.BOARD_POST,
    "board.read": EventKind.BOARD_READ,
}

# Agent session phases -> schema VM states (scrubber VM_LIFECYCLE enum).
_VM_STATES = {"started": "ready", "deleted": "reaped"}
_TOOL_CATEGORY = {
    "bash": "shell",
    "bench": "shell",
    "search": "shell",
    "read_file": "editor",
    "write_file": "editor",
    "edit_file": "editor",
    "finish": "editor",
}
_REFEREE_ACTIONS = frozenset({"continue", "stop_plateau", "stop_regressed"})
# live_agent CostSource -> scrubber SPEND_PROVENANCE. "free"/"held" have no
# honest public provenance, so they stay private.
_SPEND_PROVENANCE = {"provider": "provider", "pricing": "estimated"}
_BOARD_TAGS = {
    "finding": "FINDING",
    "failure": "FAILURE",
    "hypothesis": "HYPOTHESIS",
    "milestone": "MILESTONE",
}
_LEG_NICHE_META_KEYS: frozenset[str] = frozenset({"seed_niche_key", "result_niche_key"})
_NICHE_BOUNDED_STRING_KEYS: frozenset[str] = frozenset(
    {"niche_key", "primary_path", "seed_niche_key", "result_niche_key", "reason", "error"}
)
_MAX_NICHE_FIELD_CHARS = 256
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]+")


def _bound_niche_str(value: str, limit: int = _MAX_NICHE_FIELD_CHARS) -> str:
    cleaned = _CONTROL_CHARS_RE.sub(" ", value).strip()
    if len(cleaned) > limit:
        return cleaned[:limit]
    return cleaned


def episode_vm_id(rollout_id: str) -> str:
    """Stable per-episode VM identity shared by DVR envelopes, leases, and board slots.

    The worker session id is only known after the agent boots its VM, but the
    board slot and coordinator lease must exist before the first prompt. One
    rollout owns exactly one research VM, so the rollout-scoped id is the
    envelope ``vm_id`` everywhere; the worker ``session_id`` stays in the
    private payload.
    """
    return f"{rollout_id}-vm"


def _finite_float(value: object) -> float | None:
    if type(value) is int:
        try:
            out = float(value)
        except OverflowError:
            return None
        return out if math.isfinite(out) else None
    if type(value) is float and math.isfinite(value):
        return value
    return None


_HOST_TELEMETRY_EVENT_KINDS: frozenset[str] = frozenset(
    {"oracle.verdict", "witness.screen", "niche.inserted", "niche.updated"}
)


def host_telemetry_payload(
    raw: HostTelemetrySummary | Mapping[str, object] | None,
) -> dict[str, object] | None:
    """Strictly re-validated compact host telemetry dict, or ``None`` when absent/invalid."""
    if raw is None:
        return None
    try:
        # Dataclass instances are re-validated too: construction is unchecked.
        parsed = parse_host_telemetry(
            host_telemetry_compact(raw) if isinstance(raw, HostTelemetrySummary) else raw
        )
    except (ValueError, TypeError):
        return None
    return host_telemetry_compact(parsed) if parsed is not None else None


def _coerce_host_telemetry(raw: object) -> dict[str, object] | None:
    if isinstance(raw, HostTelemetrySummary):
        return host_telemetry_payload(raw)
    if isinstance(raw, Mapping):
        return host_telemetry_payload(cast(Mapping[str, object], raw))
    return None


def project_fleet_payload(kind: str, payload: Mapping[str, object]) -> dict[str, object]:
    """Add the SwarmEvent v1 keys the DVR fold and summary projection read."""
    out = dict(payload)
    hw_key = (
        "host_telemetry"
        if kind in _HOST_TELEMETRY_EVENT_KINDS
        else "best_host_telemetry"
        if kind == "frontier.update"
        else None
    )
    if hw_key is not None and hw_key in out:
        # Only re-validated, bounded host-attested numbers reach the event store.
        compact = _coerce_host_telemetry(out.pop(hw_key))
        if compact is not None:
            out[hw_key] = compact
    if kind == "vm.session":
        phase = out.get("phase")
        state = _VM_STATES.get(phase) if isinstance(phase, str) else None
        if state is not None and "state" not in out:
            out["state"] = state
    elif kind == "llm.turn":
        turn = out.get("turn")
        if type(turn) is int and "turn_index" not in out:
            out["turn_index"] = turn
        source = out.get("cost_source")
        provenance = _SPEND_PROVENANCE.get(source) if isinstance(source, str) else None
        if provenance is not None and "spend_provenance" not in out:
            out["spend_provenance"] = provenance
    elif kind == "tool.exec":
        tool = out.get("tool")
        category = _TOOL_CATEGORY.get(tool) if isinstance(tool, str) else None
        if category is not None and "category" not in out:
            out["category"] = category
    elif kind == "oracle.started":
        out.setdefault("name", "oracle_started")
        out.setdefault("value", 1.0)
    elif kind == "witness.screen":
        escalated = out.get("escalated")
        if "name" not in out:
            if escalated is True:
                out["name"] = "witness_screen_escalated"
            elif escalated is False:
                out["name"] = "witness_screen_rejected"
            else:
                out["name"] = "witness_screen"
        if "value" not in out:
            metric = _finite_float(out.get("metric"))
            out["value"] = metric if metric is not None else (1.0 if escalated is True else 0.0)
    elif kind == "witness.admission":
        outcome = out.get("outcome")
        if "name" not in out:
            out["name"] = (
                "witness_admission_timeout" if outcome == "timeout" else "witness_admission"
            )
        if "value" not in out:
            wait_ms = _finite_float(out.get("queue_wait_ms"))
            out["value"] = wait_ms if wait_ms is not None else 0.0
    elif kind == "witness.saved":
        # One event per replicate not run, so a plain count is the saving.
        out.setdefault("name", "witness_saved")
        out.setdefault("value", 1.0)
    elif kind == "referee.verdict":
        action = out.get("action")
        if "name" not in out:
            out["name"] = (
                f"referee_verdict:{action}"
                if isinstance(action, str) and action in _REFEREE_ACTIONS
                else "referee_verdict"
            )
        if "value" not in out:
            confidence = _finite_float(out.get("confidence"))
            out["value"] = (
                confidence if confidence is not None else (1.0 if out.get("stop") is True else 0.0)
            )
        turn = out.get("turn")
        if type(turn) is int and "step" not in out:
            out["step"] = turn
    elif kind == "referee.error":
        out.setdefault("name", "referee_error")
        out.setdefault("value", 1.0)
        turn = out.get("turn")
        if type(turn) is int and "step" not in out:
            out["step"] = turn
    elif kind in ("niche.selected", "niche.inserted", "niche.updated"):
        out.setdefault("name", kind.replace(".", "_"))
        if "value" not in out:
            metric = _finite_float(out.get("metric"))
            out["value"] = metric if metric is not None else 1.0
        if type(out.get("step")) is not int:
            for key in ("step_added", "total_selections"):
                candidate = out.get(key)
                if type(candidate) is int:
                    out["step"] = candidate
                    break
        for str_key in _NICHE_BOUNDED_STRING_KEYS:
            raw_val = out.get(str_key)
            if isinstance(raw_val, str):
                out[str_key] = _bound_niche_str(raw_val)
    elif kind == "niche.error":
        out.setdefault("name", "niche_error")
        out.setdefault("value", 1.0)
        for str_key in _NICHE_BOUNDED_STRING_KEYS:
            raw_val = out.get(str_key)
            if isinstance(raw_val, str):
                out[str_key] = _bound_niche_str(raw_val)
    elif kind == "leg.completed":
        for str_key in _LEG_NICHE_META_KEYS:
            raw_val = out.get(str_key)
            if isinstance(raw_val, str):
                out[str_key] = _bound_niche_str(raw_val)
    return out


def frontier_event(
    *,
    problem_id: str,
    best_metric: float | None,
    best_attempt_id: str | None,
    marginal_delta: float,
    step: int,
    best_host_telemetry: HostTelemetrySummary | None = None,
) -> dict[str, object]:
    """Frontier payload with the numeric ``value`` and monotonic ``step`` the DVR keeps.

    ``best_host_telemetry`` (the host-attested Witness hardware profile of the
    frontier best) is added only when known, so legacy payloads are unchanged
    and the DVR keyframe ``frontier`` entry carries it verbatim.
    """
    payload: dict[str, object] = {
        "problem_id": problem_id,
        "step": step,
        "best_attempt_id": best_attempt_id,
        "marginal_delta": marginal_delta,
    }
    if best_metric is not None:
        payload["value"] = float(best_metric)
        payload["best_metric"] = best_metric
    if best_host_telemetry is not None:
        payload["best_host_telemetry"] = host_telemetry_compact(best_host_telemetry)
    return payload


def board_post_event(
    post: BoardPost, *, node_id: str | None = None
) -> tuple[dict[str, object], dict[str, str | None]]:
    """Payload and envelope identity for a signed board post (body stays on the board).

    ``node_id`` overrides the board's coordinator node slug with the DVR node id
    of the episode, so the envelope matches the VM_LIFECYCLE events of that VM.
    """
    tag = next((_BOARD_TAGS[t] for t in post.tags if t in _BOARD_TAGS), None)
    payload: dict[str, object] = {
        "post_id": f"board-{post.seq}",
        "seq": post.seq,
        "channel": post.channel,
        "pinned": post.pinned,
    }
    if tag is not None:
        payload["tag"] = tag
    identity: dict[str, str | None] = {
        "node_id": node_id if node_id is not None else post.node_id,
        "vm_id": post.vm_id,
        "agent_id": post.agent_id,
        "cohort": post.cohort_id,
    }
    return payload, identity


def leg_table(
    records: list[LegRecord],
    *,
    niche_meta: Sequence[Mapping[str, object] | None] | None = None,
) -> dict[str, list[dict[str, object]]]:
    rows: list[dict[str, object]] = []
    for idx, leg in enumerate(records):
        row = leg.model_dump()
        if niche_meta is not None and idx < len(niche_meta):
            extra = niche_meta[idx]
            if extra:
                for key in sorted(_LEG_NICHE_META_KEYS):
                    if key not in extra:
                        continue
                    val = extra[key]
                    if val is None:
                        row[key] = None
                    elif isinstance(val, str):
                        row[key] = _bound_niche_str(val)
        rows.append(row)
    return {"legs": rows}
