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

from collections.abc import Mapping, Sequence

from swarmlab.telemetry.schema import EventKind

from .board import BoardPost

__all__ = [
    "FLEET_EVENT_KINDS",
    "board_post_event",
    "board_read_event",
    "episode_vm_id",
    "frontier_event",
    "project_fleet_payload",
]

FLEET_EVENT_KINDS: dict[str, EventKind] = {
    "vm.session": EventKind.VM_LIFECYCLE,
    "vm.lifecycle": EventKind.VM_LIFECYCLE,
    "llm.turn": EventKind.LLM_TURN,
    "tool.exec": EventKind.TOOL_EXEC,
    # A Witness start notification is not a verdict: keep it out of ORACLE_VERDICT
    # so DVR consumers never read a start as an outcome.
    "oracle.started": EventKind.METRIC_SAMPLE,
    "oracle.verdict": EventKind.ORACLE_VERDICT,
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
    "search": "shell",
    "read_file": "editor",
    "write_file": "editor",
    "finish": "editor",
}
# live_agent CostSource -> scrubber SPEND_PROVENANCE. "free"/"held" have no
# honest public provenance, so they stay private.
_SPEND_PROVENANCE = {"provider": "provider", "pricing": "estimated"}
_BOARD_TAGS = {
    "finding": "FINDING",
    "failure": "FAILURE",
    "hypothesis": "HYPOTHESIS",
    "milestone": "MILESTONE",
}


def episode_vm_id(rollout_id: str) -> str:
    """Stable per-episode VM identity shared by DVR envelopes, leases, and board slots.

    The worker session id is only known after the agent boots its VM, but the
    board slot and coordinator lease must exist before the first prompt. One
    rollout owns exactly one research VM, so the rollout-scoped id is the
    envelope ``vm_id`` everywhere; the worker ``session_id`` stays in the
    private payload.
    """
    return f"{rollout_id}-vm"


def project_fleet_payload(kind: str, payload: Mapping[str, object]) -> dict[str, object]:
    """Add the SwarmEvent v1 keys the DVR fold and summary projection read."""
    out = dict(payload)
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
    return out


def frontier_event(
    *,
    problem_id: str,
    best_metric: float | None,
    best_attempt_id: str | None,
    marginal_delta: float,
    step: int,
) -> dict[str, object]:
    """Frontier payload with the numeric ``value`` and monotonic ``step`` the DVR keeps."""
    payload: dict[str, object] = {
        "problem_id": problem_id,
        "step": step,
        "best_attempt_id": best_attempt_id,
        "marginal_delta": marginal_delta,
    }
    if best_metric is not None:
        payload["value"] = float(best_metric)
        payload["best_metric"] = best_metric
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


def board_read_event(
    *,
    post_seqs: Sequence[int],
    post_hashes: Sequence[str],
    after_seq: int,
    kind_filter: str,
    count: int,
    source: str = "tool",
    problem_id: str | None = None,
    turn: int | None = None,
) -> dict[str, object]:
    """Typed payload for a ``board.read`` causal-lineage telemetry event."""
    payload: dict[str, object] = {
        "post_seqs": [int(s) for s in post_seqs],
        "post_hashes": [str(h) for h in post_hashes],
        "after_seq": int(after_seq),
        "kind_filter": str(kind_filter),
        "count": int(count),
        "source": str(source),
    }
    if problem_id is not None:
        payload["problem_id"] = problem_id
    if turn is not None:
        payload["turn"] = int(turn)
    return payload
