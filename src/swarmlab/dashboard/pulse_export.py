"""Offline fleet pulse: worker ``/v1/health`` payloads in, one public ``swarmlab.pulse.v1`` out.

:func:`aggregate_pulse` reads named fields of each payload and publishes only counts, sums and one
worst state. :func:`export_pulse` checks a pulse again and replaces one JSON file atomically.
Neither reads a clock, the network or the environment. A refusal never repeats a node name or
payload content, and leaves an existing file as it was.

What a pulse does not show:

- Schema v1 has no field for simulated data, so callers must pass real health payloads only.
- It has no requests per second.
- A partial fleet is visible only in the counts: ``reachable`` against ``expected``, and
  ``hibernation_reporting_nodes`` and ``storage.reporting_nodes`` against ``reachable``.
- A reachable node without valid slot counts adds nothing to the exec slots. No count shows that.
- Only the published ``hibernation_v1`` fields are checked, so a block that the registry rejects
  for a field that is not published still counts as reporting.
- Workers with ``hibernation_v1`` include running verifies in their active exec slots. Others do
  not, so a mixed fleet adds up both meanings.
- The exporter does not check that ``publisher_seq`` increases. That is up to the caller.
- The leak gate knows patterns, not this fleet's names. ``run`` and ``gateway`` come from the
  caller, who must not put a private name in ``run_id`` or ``problem_id``.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from contextlib import suppress
from pathlib import Path
from typing import Final, NamedTuple, cast

from pydantic import BaseModel, ValidationError

from swarmlab.common.bounded_io import (
    BoundedIOError,
    atomic_write_bytes,
    check_json_tree,
    is_strict_int,
)
from swarmlab.contracts.mission_control import (
    MAX_PULSE_BYTES,
    PULSE_SCHEMA_V1,
    PublicLeakError,
    PulseDocument,
    PulseGateway,
    PulseRun,
    canonical_mission_bytes,
    parse_pulse_document,
)
from swarmlab.dashboard.static_export import StaticExportError, StaticExportLeakError

__all__ = ["aggregate_pulse", "export_pulse"]

type _Payload = Mapping[object, object]

# The limits and the SHA rule are those of ``swarmlab.cluster.registry``, which this layer may not
# import. The tests compare both.
_MAX_COUNT: Final = 1 << 20
_SAFE_INT_BITS: Final = 53
_MAX_BUILD_SHA_CHARS: Final = 128
_HEX_SHA_RE: Final = re.compile(r"[0-9a-fA-F]{7,64}", re.ASCII)

# Worker state to pulse state. Anything else is unknown.
_STORAGE_STATES: Final[Mapping[str, str]] = {
    "ok": "ok",
    "warning": "warn",
    "warn": "warn",
    "degraded": "degraded",
    "critical": "critical",
}
_STORAGE_SEVERITY: Final = ("ok", "warn", "degraded", "critical")


class _Hibernation(NamedTuple):
    """The published counts of one ``hibernation_v1`` block. The names are the wire names."""

    active_exec_slots: int
    max_active_exec_slots: int
    logical_sessions: int
    hibernated_session_slots: int
    wake_queue_depth: int


def _counts(raw: _Payload, *names: str) -> tuple[int, ...] | None:
    """Return the named counts, or None if any is missing, not an exact int or out of range."""
    values = [raw.get(name) for name in names]
    valid = tuple(value for value in values if is_strict_int(value) and 0 <= value <= _MAX_COUNT)
    return valid if len(valid) == len(names) else None


def _hibernation(payload: _Payload) -> _Hibernation | None:
    block = payload.get("hibernation_v1")
    if not isinstance(block, Mapping):
        return None
    raw = cast(_Payload, block)
    counts = _counts(raw, *_Hibernation._fields)
    if _counts(raw, "version") != (1,) or counts is None:
        return None
    report = _Hibernation(*counts)
    consistent = (
        report.active_exec_slots <= report.max_active_exec_slots
        and report.wake_queue_depth <= report.hibernated_session_slots
    )
    return report if consistent else None


def _storage_state(payload: _Payload) -> str | None:
    """Return the pulse state of one node, or None if it is unknown."""
    block = payload.get("storage_health")
    state = cast(_Payload, block).get("state") if isinstance(block, Mapping) else None
    return _STORAGE_STATES.get(state) if isinstance(state, str) else None


def _is_build_sha(value: object) -> bool:
    return (
        isinstance(value, str)
        and 0 < len(value) <= _MAX_BUILD_SHA_CHARS
        and not any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in value)
    )


def _matches_build(value: object, target: str) -> bool:
    """Apply the registry's prefix rule. ``target`` is valid, so an equal ``value`` is too."""
    if not isinstance(value, str):
        return False
    if value == target:
        return True
    if not (_HEX_SHA_RE.fullmatch(value) and _HEX_SHA_RE.fullmatch(target)):
        return False
    a, b = value.lower(), target.lower()
    return a.startswith(b) or b.startswith(a)


def _plain(name: str, model: BaseModel) -> dict[str, object]:
    """Dump a caller's model so that it is validated again: ``model_copy`` skips validation."""
    # JSON mode would turn a wrong True into a valid 1. Warnings would print values that do not fit.
    with suppress(ValueError, TypeError, RecursionError):
        return model.model_dump(by_alias=True, warnings=False)
    raise StaticExportError(f"pulse refused: {name} cannot be serialized")


def _check(fields: Mapping[str, object]) -> tuple[PulseDocument, bytes]:
    """Validate and leak-check the exact bytes to publish. Return them with their document."""
    try:
        check_json_tree(fields, max_int_bits=_SAFE_INT_BITS)
        data = canonical_mission_bytes(PulseDocument.model_validate(fields))
        return parse_pulse_document(data), data
    except PublicLeakError as exc:
        error = StaticExportLeakError(f"pulse refused: {exc}")
    except ValidationError as exc:
        # The models are closed, so a location holds schema names only.
        places = {".".join(map(str, item["loc"])) or "document" for item in exc.errors()}
        error = StaticExportError(f"pulse refused: invalid {', '.join(sorted(places))}")
    except BoundedIOError:
        error = StaticExportError("pulse refused: a value is not finite or not JSON-safe")
    except (ValueError, TypeError, RecursionError) as exc:
        error = StaticExportError(f"pulse refused: {type(exc).__name__}")
    # Raised outside the handlers: a chained error could hold the refused content.
    raise error


def aggregate_pulse(
    health: Mapping[str, object],
    *,
    publisher_seq: int,
    sampled_at: str,
    target_build: str | None = None,
    gateway: PulseGateway | None = None,
    run: PulseRun | None = None,
) -> PulseDocument:
    """Aggregate one health payload per expected node, or None for a node that did not answer.

    The keys are the caller's private node names. Only their number is used. A node is reachable
    if its payload is an object with ``ok: true`` and a valid ``active_verifies``. A malformed
    optional block does not hide a node, but the node does not count as reporting that block.
    A worker count above 2**20 is invalid, so one broken worker cannot overflow a sum.

    Raises ``StaticExportError``, or ``StaticExportLeakError`` for private text.
    """
    if target_build is not None and not _is_build_sha(target_build):
        raise StaticExportError("pulse refused: invalid target build")
    payloads = [cast(_Payload, item) for item in health.values() if isinstance(item, Mapping)]
    daemons = [item for payload in payloads if isinstance(item := payload.get("daemon_id"), str)]
    if len(set(daemons)) != len(daemons):
        raise StaticExportError("pulse refused: two nodes report the same daemon")

    nodes = [
        (payload, verifies[0])
        for payload in payloads
        if payload.get("ok") is True and (verifies := _counts(payload, "active_verifies"))
    ]
    sleepers: list[_Hibernation] = []
    slots: list[tuple[int, ...]] = []
    for payload, _ in nodes:
        report = _hibernation(payload)
        if report is not None:
            sleepers.append(report)
            slots.append((report.active_exec_slots, report.max_active_exec_slots))
        elif (plain := _counts(payload, "active_slots", "max_slots")) and plain[0] <= plain[1]:
            slots.append(plain)
    states = [state for payload, _ in nodes if (state := _storage_state(payload)) is not None]
    free = [found[0] for payload, _ in nodes if (found := _counts(payload, "free_verify_slots"))]

    document, _ = _check(
        {
            "schema": PULSE_SCHEMA_V1,
            "publisher_seq": publisher_seq,
            "sampled_at": sampled_at,
            "nodes": {
                "expected": len(health),
                "reachable": len(nodes),
                "on_target_build": None
                if target_build is None
                else sum(_matches_build(p.get("build_sha"), target_build) for p, _ in nodes),
            },
            "sandboxes": {
                "active_exec_slots": sum(active for active, _ in slots),
                "max_active_exec_slots": sum(maximum for _, maximum in slots),
                "logical_sessions": sum(s.logical_sessions for s in sleepers) if sleepers else None,
                "hibernated_session_slots": sum(s.hibernated_session_slots for s in sleepers)
                if sleepers
                else None,
                "wake_queue_depth": sum(s.wake_queue_depth for s in sleepers) if sleepers else None,
                "hibernation_reporting_nodes": len(sleepers),
            },
            "storage": {
                "worst_state": max(states, key=_STORAGE_SEVERITY.index, default="unknown"),
                "reporting_nodes": len(states),
            },
            "witness": {
                "active_verifies": sum(verifies for _, verifies in nodes),
                "available_slots": sum(free) if nodes and len(free) == len(nodes) else None,
            },
            "gateway": None if gateway is None else _plain("gateway", gateway),
            "run": None if run is None else _plain("run", run),
        }
    )
    return document


def export_pulse(document: PulseDocument, output: Path) -> str:
    """Check ``document`` again, write its canonical JSON to ``output`` and return the SHA-256.

    The parent directory must exist. A symlink anywhere in the path and an ``output`` that is not
    a regular file are refused. Raises ``StaticExportError``, or ``StaticExportLeakError`` for
    private text.
    """
    _, data = _check(_plain("document", document))
    try:
        # Without the temp prefix, so that no part of the path is resolved through a symlink.
        return atomic_write_bytes(
            output, data, max_bytes=MAX_PULSE_BYTES, durable=True, resolve_tmp_prefix=False
        )
    except (OSError, ValueError) as exc:
        # The original text can hold the local path.
        known = isinstance(exc, OSError) and exc.errno
        reason = os.strerror(known) if known else type(exc).__name__
    raise StaticExportError(f"the pulse was not written: {reason}")
