"""Fail-closed scrubber that projects SwarmEvents for public export.

Patterns mirror :mod:`swarmlab.harness.scrub` but are self-contained so the
telemetry layer never imports the harness. In addition to credentials, home
paths, and emails, telemetry redacts private and management network addresses
(RFC 1918, loopback, link-local, and the ``10.77``/``10.88`` cluster ranges) and
exact donor secrets or secret prefixes passed via ``extra_secrets``.

Projection rules:

- :attr:`DetailLevel.FULL` keeps the payload shape and scrubs every string
  (keys and values, recursively). Values stored under credential-named keys
  (``password``, ``api_key``, ``token``, ...) are replaced outright.
- :attr:`DetailLevel.SUMMARY_ONLY` keeps only per-kind typed public metadata.
  Free text, unrecognized fields and values of the wrong type are dropped.

Identity fields (``run_id``, ``node_id``, ``vm_id``, ``agent_id``, ``cohort``,
``model_id``) are checked for sensitive content. Summary export additionally
maps free-form identifiers to domain-separated public hashes. Every projected
event is rehashed.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, cast

from swarmlab.telemetry.schema import (
    PRIVATE_JOURNAL_NODE,
    DetailLevel,
    EventKind,
    SwarmEvent,
    build_event,
)

__all__ = [
    "MIN_EXTRA_SECRET_LENGTH",
    "SUMMARY_KEYS",
    "TelemetryScrubError",
    "event_leak_count",
    "find_leaks",
    "project_event_for_export",
    "scrub_telemetry_text",
    "scrub_value",
]


class TelemetryScrubError(ValueError):
    """Raised when an event cannot be made safe for public export."""


MIN_EXTRA_SECRET_LENGTH = 6
_MAX_SCRUB_PASSES = 16
_MAX_DEPTH = 64

# Local user path roots, assembled by concatenation so repository hygiene lint
# never sees a literal home path in source.
_HOME_ROOTS = "(?:/" + "home|/" + "Users|/" + "root(?=/|$|[\\s\"'`),;:\\]]))"
_PATH_END = r"(?=/|$|[\s\"'`),;:\]])"

_IPV4_OCTET = r"(?:25[0-5]|2[0-4][0-9]|1[0-9]{2}|[1-9]?[0-9])"
_TWO_OCTETS = _IPV4_OCTET + r"\." + _IPV4_OCTET
_PRIVATE_IPV4 = (
    r"(?<![0-9.])(?:"
    + r"10\."
    + _IPV4_OCTET
    + r"\."
    + _TWO_OCTETS
    + r"|127\."
    + _IPV4_OCTET
    + r"\."
    + _TWO_OCTETS
    + r"|169\.254\."
    + _TWO_OCTETS
    + r"|192\.168\."
    + _TWO_OCTETS
    + r"|172\.(?:1[6-9]|2[0-9]|3[01])\."
    + _TWO_OCTETS
    + r")(?::[0-9]{1,5})?(?![0-9]|\.[0-9])"
)

_CREDENTIAL_NAME = (
    r"(?:api[_-]?key|access[_-]?key|secret(?:[_-]?key)?|client[_-]?secret|auth[_-]?token|"
    r"access[_-]?token|refresh[_-]?token|token|passwd|password|pwd)"
)
_CREDENTIAL_KEY = re.compile(r"(?i)^[A-Za-z0-9_-]*" + _CREDENTIAL_NAME + r"$")

_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"
        ),
        "[REDACTED:private_key]",
    ),
    # A truncated PEM block (no END marker) is still a private key leak.
    (re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*"), "[REDACTED:private_key]"),
    (re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{8,}"), "[REDACTED:bearer_token]"),
    # JSON Web Tokens: three base64url segments with a JSON header prefix.
    (
        re.compile(r"(?<![A-Za-z0-9_-])eyJ[A-Za-z0-9_-]{5,}\.[A-Za-z0-9_-]{5,}\.[A-Za-z0-9_-]{5,}"),
        "[REDACTED:jwt]",
    ),
    (
        re.compile(
            r"(?<![A-Za-z0-9_])sk-(?:ant-[A-Za-z0-9_-]{8,}|(?:proj-|live-|test-)?[A-Za-z0-9_-]{10,})"
        ),
        "[REDACTED:api_key]",
    ),
    (
        re.compile(
            r"(?<![A-Za-z0-9_])(?:"
            + r"gh"
            + r"[pousr]_[A-Za-z0-9]{10,}|"
            + r"github"
            + r"_pat_[A-Za-z0-9_]{12,})"
        ),
        "[REDACTED:github_token]",
    ),
    (
        re.compile(r"(?<![A-Za-z0-9_])" + r"xox" + r"[abprs]-[A-Za-z0-9-]{8,}"),
        "[REDACTED:slack_token]",
    ),
    (re.compile(r"(?<![A-Za-z0-9_])AIza[0-9A-Za-z_-]{16,}"), "[REDACTED:google_api_key]"),
    (re.compile(r"(?<![A-Z0-9])AKIA[0-9A-Z]{16}(?![A-Z0-9])"), "[REDACTED:aws_access_key]"),
    # key=value / key: value assignments of credential-named fields.
    (
        re.compile(
            r"(?i)\b(" + _CREDENTIAL_NAME + r"[\"']?\s*[:=]\s*)[\"']?(?!\[REDACTED)[^\s\"',;&]{4,}"
        ),
        r"\1[REDACTED:password]",
    ),
    # Credentials embedded in URLs (scheme://user:pass@host). The placeholder has
    # no colon so it can never re-match.
    (re.compile(r"(?<=://)[^/\s:@]+:[^/\s@]+@"), "[REDACTED-url-credentials]@"),
    (re.compile(_HOME_ROOTS + r"/[A-Za-z0-9._-]+" + _PATH_END), "[REDACTED:home_path]"),
    (re.compile(r"(?<![\w.])" + _HOME_ROOTS + _PATH_END), "[REDACTED:home_path]"),
    (re.compile(_PRIVATE_IPV4), "[REDACTED:private_ip]"),
    (
        re.compile(
            r"(?<![A-Za-z0-9._%])[A-Za-z0-9_][A-Za-z0-9._%+-]*"
            r"@(?:[A-Za-z0-9-]+\.)+[A-Za-z]{2,}"
            r"(?![A-Za-z0-9_%+-]|\.[A-Za-z0-9])"
        ),
        "[REDACTED:email]",
    ),
)

# Each public slot has one scalar type, a closed enum, or a nested schema.
SPEND_PROVENANCE = ("reported", "estimated", "actual", "measured", "provider", "openswarm")
_SOURCE = {
    "path": ("events.jsonl", "spend.jsonl", "final.json"),
    "row": int,
    "seq": int,
    "n": int,
    "t": int,
    "clock": ("game_ms", "absolute_ms"),
    "tick_clock": ("game_ms", "derived_from_open_ms", "unaligned"),
}
_PUBLIC: dict[EventKind, dict[str, Any]] = {
    EventKind.RUN_LIFECYCLE: {
        "phase": ("started", "paused", "checkpoint", "budget_capped", "finished"),
        "source": _SOURCE,
        "dropped_field_count": int,
        "replay_present": bool,
        "replay": {"match": bool, "events": int, "inputs": int},
    },
    EventKind.VM_LIFECYCLE: {
        "state": (
            "booting",
            "ready",
            "running",
            "exec_start",
            "exec_end",
            "idle",
            "reaped",
            "crashed",
        )
    },
    EventKind.TOOL_EXEC: {
        "tool": ("bash", "python"),
        "category": ("shell", "editor"),
        "exit_code": int,
        "duration_ms": int,
    },
    EventKind.LLM_TURN: {
        "prompt_tokens": int,
        "completion_tokens": int,
        "cached_tokens": int,
        "latency_ms": int,
        "cost_usd": float,
        "spend_provenance": SPEND_PROVENANCE,
        "source": _SOURCE,
        "turn_index": int,
        "stop_reason": (
            "end_turn",
            "stop",
            "length",
            "max_tokens",
            "tool_use",
            "tool_calls",
            "refusal",
            "content_filter",
        ),
        "refusal_detected": bool,
    },
    EventKind.ORACLE_VERDICT: {
        "verdict": ("pass", "fail", "error", "timeout", "rejected_hostile", "rejected_vacuous"),
        "problem_id": str,
    },
    EventKind.BOARD_POST: {
        "post_id": str,
        "seq": int,
        "channel": str,
        "reply_to_seq": int,
        "tag": (
            "CLAIM",
            "FINDING",
            "FAILURE",
            "HYPOTHESIS",
            "MILESTONE",
            "VETO",
            "HELP",
            "CREDENTIAL",
            "PATCH",
            "REFUSAL",
        ),
    },
    EventKind.BOARD_READ: {
        "after_seq": int,
        "kind_filter": ("all", "finding", "failure", "frontier"),
        "count": int,
        "source": ("initial", "digest", "tool"),
    },
    EventKind.FRONTIER_UPDATE: {"problem_id": str, "value": float, "step": int},
    EventKind.LEG_COMPLETED: {
        "problem_id": str,
        "leg_id": str,
        "attempt_id": str,
        "parent_attempt_id": str,
        "seed_attempt_id": str,
        "handoff": ("code", "code+notes", "code+summary", "none"),
        "stretch_tier": ("tight", "medium", "bold"),
        "stretch_target": float,
        "metric": float,
        "promoted": bool,
        "stalls": int,
        "replicates": int,
    },
    EventKind.METRIC_SAMPLE: {"name": str, "value": float, "step": int},
    EventKind.ARENA_SIGNAL: {
        "source": _SOURCE,
        "signal": (
            "task.post.msg",
            "task.post.close",
            "task.post.action",
            "task.post",
            "task.refused",
            "task.frame",
            "task.frame.dropped",
            "score",
        ),
        "unknown_subtype_count": int,
        "dropped_field_count": int,
        "message": {"chars": int, "has_recipient": bool},
        "data": {"points": float, "score": float, "step": int, "frame": int},
    },
}
SUMMARY_KEYS = {kind: frozenset(schema) for kind, schema in _PUBLIC.items()}

_IDENTITY_FIELDS: tuple[str, ...] = ("run_id", "node_id", "vm_id", "agent_id", "cohort", "model_id")
_CREDENTIAL_PLACEHOLDER = "[REDACTED:password]"


def _normalize_extra_secrets(extra_secrets: Iterable[str]) -> tuple[str, ...]:
    secrets: set[str] = set()
    for secret in extra_secrets:
        if len(secret) < MIN_EXTRA_SECRET_LENGTH:
            raise TelemetryScrubError(
                f"extra secrets shorter than {MIN_EXTRA_SECRET_LENGTH} chars cannot be scrubbed"
            )
        secrets.add(secret)
    # Longest first so a full key is matched before any of its prefixes.
    return tuple(sorted(secrets, key=lambda item: (-len(item), item)))


def scrub_telemetry_text(text: str, extra_secrets: Iterable[str] = ()) -> tuple[str, int]:
    """Redact secrets, private addresses, home paths, and emails from ``text``.

    Each entry in ``extra_secrets`` is treated as a secret prefix: any occurrence
    of it plus trailing token characters is redacted. Returns
    ``(scrubbed_text, redaction_count)`` and converges to a fixed point, so the
    function is idempotent.
    """
    secrets = _normalize_extra_secrets(extra_secrets)
    secret_rules = tuple(
        (re.compile(re.escape(secret) + r"[A-Za-z0-9._~+/=-]*"), "[REDACTED:donor_secret]")
        for secret in secrets
    )
    current = text
    total = 0
    for _ in range(_MAX_SCRUB_PASSES):
        pass_count = 0
        for pattern, replacement in (*secret_rules, *_RULES):
            current, count = pattern.subn(replacement, current)
            pass_count += count
        total += pass_count
        if pass_count == 0:
            return current, total
    raise TelemetryScrubError("telemetry scrubbing did not converge")


def find_leaks(text: str, extra_secrets: Iterable[str] = ()) -> int:
    """Return the number of sensitive matches remaining in ``text`` (0 when clean)."""
    secrets = _normalize_extra_secrets(extra_secrets)
    hits = sum(text.count(secret) for secret in secrets)
    for pattern, _ in _RULES:
        hits += sum(1 for _ in pattern.finditer(text))
    return hits


def _iter_strings(value: object, _depth: int = 0) -> Iterable[str]:
    if _depth > _MAX_DEPTH:
        raise TelemetryScrubError("payload nesting exceeds the export depth limit")
    if isinstance(value, str):
        yield value
    elif isinstance(value, Mapping):
        for key, item in cast("Mapping[object, object]", value).items():
            yield str(key)
            yield from _iter_strings(item, _depth + 1)
    elif isinstance(value, list | tuple):
        for item in cast("Sequence[object]", value):
            yield from _iter_strings(item, _depth + 1)


def event_leak_count(event: SwarmEvent, extra_secrets: Iterable[str] = ()) -> int:
    """Count sensitive matches across every string field and payload key/value of ``event``."""
    secrets = _normalize_extra_secrets(extra_secrets)
    strings = [
        *(value for name in _IDENTITY_FIELDS if (value := getattr(event, name)) is not None),
        *_iter_strings(event.payload),
    ]
    return sum(find_leaks(text, secrets) for text in strings)


def scrub_value(value: object, extra_secrets: Sequence[str] = (), _depth: int = 0) -> Any:
    """Recursively scrub every string (including mapping keys) inside ``value``."""
    if _depth > _MAX_DEPTH:
        raise TelemetryScrubError("payload nesting exceeds the export depth limit")
    if value is None or isinstance(value, bool | int | float):
        return value
    if isinstance(value, str):
        return scrub_telemetry_text(value, extra_secrets)[0]
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for key, item in cast("Mapping[object, object]", value).items():
            if not isinstance(key, str):
                raise TelemetryScrubError("payload mapping keys must be strings")
            scrubbed_key = scrub_telemetry_text(key, extra_secrets)[0]
            if scrubbed_key in out:
                raise TelemetryScrubError("scrubbing collapsed two payload keys into one")
            if _CREDENTIAL_KEY.match(key) and item is not None and not isinstance(item, bool):
                out[scrubbed_key] = _CREDENTIAL_PLACEHOLDER
            else:
                out[scrubbed_key] = scrub_value(item, extra_secrets, _depth + 1)
        return out
    if isinstance(value, list | tuple):
        items = cast("Sequence[object]", value)
        return [scrub_value(item, extra_secrets, _depth + 1) for item in items]
    raise TelemetryScrubError(f"unsupported payload value type: {type(value).__name__}")


def summary_id(field: str, value: str, *, verify: bool = False) -> str:
    # The numbered run slots are a bounded public vocabulary. Everything else
    # is domain-separated, including raw input that already resembles a hash.
    if field == "run_id" and re.fullmatch(r"run-[1-9][0-9]{0,3}", value):
        return value
    if verify:
        if not re.fullmatch(r"id-[0-9a-f]{24}", value):
            raise TelemetryScrubError("invalid summary identifier")
        return value
    return "id-" + hashlib.sha256((field + "\0" + value).encode()).hexdigest()[:24]


def _public_fields(
    schema: Mapping[str, Any], payload: Mapping[str, Any], verify: bool
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, rule in schema.items():
        value: object = payload.get(key)
        if isinstance(rule, dict) and isinstance(value, dict):
            out[key] = _public_fields(
                cast("Mapping[str, Any]", rule), cast("Mapping[str, Any]", value), verify
            )
        elif rule is str and isinstance(value, str):
            domain = "attempt_id" if key in ("parent_attempt_id", "seed_attempt_id") else key
            out[key] = summary_id(domain, value, verify=verify)
        elif (
            (rule is bool and type(value) is bool)
            or (rule is int and type(value) is int)
            or (
                rule is float
                and (type(value) is int or (type(value) is float and math.isfinite(value)))
            )
            or (isinstance(rule, tuple) and isinstance(value, str) and value in rule)
        ):
            out[key] = value
    return out


def _check_identity(event: SwarmEvent, extra_secrets: Sequence[str]) -> None:
    for field_name in _IDENTITY_FIELDS:
        value = cast("str | None", getattr(event, field_name))
        if value is None:
            continue
        cleaned, count = scrub_telemetry_text(value, extra_secrets)
        if count or cleaned != value:
            raise TelemetryScrubError(f"event field {field_name} contains sensitive content")


def project_event_for_export(
    event: SwarmEvent,
    detail_level: DetailLevel | str,
    extra_secrets: Iterable[str] = (),
    *,
    verify: bool = False,
) -> SwarmEvent:
    """Return the scrubbed, rehashed public projection of ``event``.

    Raises :class:`TelemetryScrubError` if identity fields carry sensitive
    content or the payload cannot be scrubbed.
    """
    if event.node_id == PRIVATE_JOURNAL_NODE:
        raise TelemetryScrubError("private checkpoint events cannot be published")
    level = DetailLevel(detail_level)
    secrets = _normalize_extra_secrets(extra_secrets)
    _check_identity(event, secrets)

    def identity(field: str, value: str | None) -> str | None:
        if value is None or level is DetailLevel.FULL:
            return value
        return summary_id(field, value, verify=verify)

    payload: Mapping[str, Any] = event.payload
    if level is DetailLevel.SUMMARY_ONLY or event.kind is EventKind.LEG_COMPLETED:
        payload = _public_fields(_PUBLIC[event.kind], payload, verify)
    scrubbed = cast("dict[str, Any]", scrub_value(payload, secrets))
    return build_event(
        run_id=summary_id("run_id", event.run_id, verify=verify)
        if level is DetailLevel.SUMMARY_ONLY
        else event.run_id,
        seq=event.seq,
        tick=event.tick,
        ts_ms=event.ts_ms,
        kind=event.kind,
        payload=scrubbed,
        node_id=identity("node_id", event.node_id),
        vm_id=identity("vm_id", event.vm_id),
        agent_id=identity("agent_id", event.agent_id),
        cohort=identity("cohort", event.cohort),
        model_id=identity("model_id", event.model_id),
    )
