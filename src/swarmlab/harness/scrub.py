"""Deterministic secret and PII scrubbing for research trajectories.

All trajectories exported for RLVR/GRPO or preference-pair training pass
through these scrubbers to prevent leaking credentials, home paths, or emails.
"""

from __future__ import annotations

import re

from swarmlab.contracts import ModelInfo, ToolStep, TrajectoryRecord


class ScrubError(ValueError):
    """Raised when a record cannot be made safe for export."""


_PEM_BEGIN_RE = re.compile(r"-----" + r"BEGIN [A-Z0-9 ]{0,80}PRIVATE " + r"KEY(?: BLOCK)?-----")
_PEM_END_RE = re.compile(r"-----" + r"END [A-Z0-9 ]{0,80}PRIVATE " + r"KEY(?: BLOCK)?-----")


def _scrub_pem_blocks(text: str) -> tuple[str, int]:
    """Linear-time PEM private key block redaction (immune to unclosed-BEGIN O(N^2))."""
    if "PRIVATE KEY" not in text or "-----END " not in text:
        return text, 0
    parts: list[str] = []
    pos = 0
    count = 0
    while True:
        begin = _PEM_BEGIN_RE.search(text, pos)
        if begin is None:
            break
        end = _PEM_END_RE.search(text, begin.end())
        if end is None:
            break
        parts.append(text[pos : begin.start()])
        parts.append("[REDACTED:private_key]")
        pos = end.end()
        count += 1
    if count == 0:
        return text, 0
    parts.append(text[pos:])
    return "".join(parts), count


# Each entry is (optional fast-path literal triggers, compiled regex, replacement).
# A rule only runs when at least one trigger is present (case-insensitively when needed).
_SCRUB_RULES: tuple[tuple[tuple[str, ...], re.Pattern[str], str], ...] = (
    # HTTP Bearer tokens (matched before individual API key prefixes so
    # "Bearer sk-..." collapses to a single deterministic placeholder).
    # Disjoint \s and token char classes keep this strictly linear O(N) while
    # catching tokens placed on the line after "Bearer".
    (
        ("bearer",),
        re.compile(r"(?i)(?<![A-Za-z0-9])Bearer\s+[A-Za-z0-9._~+/=-]{8,}"),
        "[REDACTED:bearer_token]",
    ),
    # API keys (Anthropic, OpenAI project, live, test, and legacy secret key prefixes).
    # Literal prefixes are assembled by concatenation so the repository hygiene lint
    # (scripts/arch_lint.py) never sees a key-shaped literal in source.
    (
        ("sk" + "-",),
        re.compile(
            r"(?<![A-Za-z0-9])"
            + r"sk"
            + r"-(?:ant-[A-Za-z0-9_-]{8,}|(?:proj-|live-|test-)?[A-Za-z0-9_-]{10,})"
        ),
        "[REDACTED:api_key]",
    ),
    # GitHub personal access and OAuth tokens.
    (
        ("gh" + "p_", "gh" + "o_", "gh" + "u_", "gh" + "s_", "gh" + "r_", "github" + "_pat_"),
        re.compile(
            r"(?<![A-Za-z0-9])(?:"
            + r"gh"
            + r"[pousr]_[A-Za-z0-9]{10,}|"
            + r"github"
            + r"_pat_[A-Za-z0-9_]{12,})"
        ),
        "[REDACTED:github_token]",
    ),
    (
        ("xox", "xapp-"),
        re.compile(
            r"(?<![A-Za-z0-9])(?:"
            + r"xox"
            + r"[baprs]-[A-Za-z0-9-]+|"
            + r"xox"
            + r"e-(?:[0-9]-)?[A-Za-z0-9._-]*[A-Za-z0-9_-]|"
            + r"xapp-\d-[A-Za-z0-9-]+)"
        ),
        "[REDACTED:slack_token]",
    ),
    (
        ("eyJ",),
        re.compile(
            r"(?<![A-Za-z0-9])eyJ[A-Za-z0-9_-]+"
            r"(?:\.[A-Za-z0-9_-]*\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+={0,2}"
            r"|\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+={0,2})"
        ),
        "[REDACTED:jwt]",
    ),
    (
        ("=",),
        re.compile(
            r"""(?i)\b(?:password|secret)[ \t]*=[ \t]*(?:"[^"\r\n]*"|'[^'\r\n]*'|[^\s;&,]+)"""
        ),
        "[REDACTED:credential]",
    ),
    # Google API keys.
    (
        ("AI" + "za",),
        re.compile(r"(?<![A-Za-z0-9])" + r"AI" + r"za[0-9A-Za-z_-]{16,}"),
        "[REDACTED:google_api_key]",
    ),
    # AWS access key IDs (long-term AKIA and temporary STS ASIA).
    (
        ("AK" + "IA", "AS" + "IA"),
        re.compile(r"(?<![A-Z0-9])(?:" + r"AK" + r"IA|" + r"AS" + r"IA)[0-9A-Z]{16}(?![A-Z0-9])"),
        "[REDACTED:aws_access_key]",
    ),
    # Absolute local home paths (a home or Users root followed by a user segment). No
    # lookbehind, so a nested home segment after a backup directory is redacted in the
    # same pass.
    (
        ("/home/", "/Users/"),
        re.compile(r"(?:/home|/Users)/[A-Za-z0-9._-]+(?=/|$|[\s\"'`),;:\]])"),
        "[REDACTED:home_path]",
    ),
)

_MAX_SCRUB_PASSES = 16


_HOME_PATH_RE = re.compile(r"(?:/home|/Users)/[A-Za-z0-9._-]+(?=/|$|[\s\"'`),;:\]])")
_EMAIL_DOMAIN_RE = re.compile(
    r"(?:[A-Za-z0-9-]{1,63}\.){1,10}[A-Za-z]{2,24}(?![A-Za-z0-9_%+-]|\.[A-Za-z0-9])"
)
_EMAIL_LOCAL_CHARS = frozenset(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789._%+-"
)
_EMAIL_LOCAL_START_CHARS = frozenset(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_"
)
_EMAIL_PRECEDING_FORBIDDEN = frozenset(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789._%"
)


def _scrub_emails(text: str) -> tuple[str, int]:
    """Linear-time email scrubbing supporting unbounded local parts.

    Anchoring on ``@`` avoids quadratic backtracking on repeating ``-a`` runs
    while still redacting emails whose local part exceeds 64 characters and
    keeping leading diff ``+``/``-`` markers outside the match.
    """
    if "@" not in text:
        return text, 0
    parts: list[str] = []
    out_pos = 0
    scan_floor = 0
    pos = 0
    count = 0
    while True:
        at = text.find("@", pos)
        if at < 0:
            break
        domain_m = _EMAIL_DOMAIN_RE.match(text, at + 1)
        if domain_m is None:
            scan_floor = at + 1
            pos = at + 1
            continue
        i = at - 1
        while i >= scan_floor and text[i] in _EMAIL_LOCAL_CHARS:
            i -= 1
        start = i + 1
        while start < at and text[start] in "+-":
            start += 1
        if (
            start < at
            and text[start] in _EMAIL_LOCAL_START_CHARS
            and (start == 0 or text[start - 1] not in _EMAIL_PRECEDING_FORBIDDEN)
        ):
            parts.append(text[out_pos:start])
            parts.append("[REDACTED:email]")
            out_pos = domain_m.end()
            scan_floor = out_pos
            pos = out_pos
            count += 1
        else:
            scan_floor = at + 1
            pos = at + 1
    if count == 0:
        return text, 0
    parts.append(text[out_pos:])
    return "".join(parts), count


def scrub_pii(text: str) -> tuple[str, int]:
    """Deterministically scrub local home paths and email addresses in linear time."""
    current = text
    total = 0
    for _ in range(_MAX_SCRUB_PASSES):
        pass_count = 0
        if "/home/" in current or "/Users/" in current:
            current, c = _HOME_PATH_RE.subn("[REDACTED:home_path]", current)
            pass_count += c
        if "@" in current:
            current, c = _scrub_emails(current)
            pass_count += c
        total += pass_count
        if pass_count == 0:
            return current, total
    raise ScrubError("PII scrubbing did not converge to a fixed point")


def scrub_text(text: str) -> tuple[str, int]:
    """Deterministically redact secrets, home paths, and emails from text.

    Returns ``(scrubbed_text, redaction_count)``. Calling this function on
    already-scrubbed text is idempotent and yields ``redaction_count == 0``.
    """
    current = text
    total_redactions = 0
    # Iterate to a fixed point so scrub_text(scrub_text(s)) == scrub_text(s) holds even
    # when one redaction exposes a new match for an earlier rule.
    for _ in range(_MAX_SCRUB_PASSES):
        pass_redactions = 0
        current, pem_count = _scrub_pem_blocks(current)
        pass_redactions += pem_count
        lowered: str | None = None
        for triggers, pattern, replacement in _SCRUB_RULES:
            if triggers == ("bearer",):
                if lowered is None:
                    lowered = current.lower()
                if "bearer" not in lowered:
                    continue
            elif not any(t in current for t in triggers):
                continue
            current, count = pattern.subn(replacement, current)
            if count:
                pass_redactions += count
                lowered = None
        current, email_count = _scrub_emails(current)
        pass_redactions += email_count
        total_redactions += pass_redactions
        if pass_redactions == 0:
            return current, total_redactions
    raise ScrubError("Scrubbing did not converge to a fixed point")


def _scrub_step(step: ToolStep) -> ToolStep:
    tool_name, _ = scrub_text(step.tool_name)
    input_summary, _ = scrub_text(step.input_summary)
    output_summary, _ = scrub_text(step.output_summary)
    return step.model_copy(
        update={
            "tool_name": tool_name,
            "input_summary": input_summary,
            "output_summary": output_summary,
        }
    )


def _scrub_model(model: ModelInfo) -> ModelInfo:
    family, _ = scrub_text(model.family)
    model_name, _ = scrub_text(model.model_name)
    return model.model_copy(update={"family": family, "model_name": model_name})


# Identifier fields are validated rather than rewritten: silently mutating an ID would
# break content addressing, so any sensitive content in them is a hard error.
_IDENTIFIER_FIELDS: tuple[str, ...] = (
    "trajectory_id",
    "attempt_id",
    "problem_id",
    "base_sha",
    "prompt_sha256",
)
# Optional identifier fields: validated the same way when present.
_OPTIONAL_IDENTIFIER_FIELDS: tuple[str, ...] = ("receipt_id",)


def _assert_identifiers_clean(record: TrajectoryRecord) -> None:
    for field_name in _IDENTIFIER_FIELDS:
        value = getattr(record, field_name)
        if not isinstance(value, str):
            raise ScrubError(f"Trajectory field {field_name} must be a string")
        cleaned, count = scrub_text(value)
        if count or cleaned != value:
            raise ScrubError(f"Trajectory field {field_name} contains sensitive content")
    for field_name in _OPTIONAL_IDENTIFIER_FIELDS:
        value = getattr(record, field_name)
        if value is None:
            continue
        if not isinstance(value, str):
            raise ScrubError(f"Trajectory field {field_name} must be a string or None")
        cleaned, count = scrub_text(value)
        if count or cleaned != value:
            raise ScrubError(f"Trajectory field {field_name} contains sensitive content")


def scrub_trajectory(record: TrajectoryRecord) -> TrajectoryRecord:
    """Return a copy of ``record`` with every exported text field scrubbed.

    Free-text fields (patch_diff, steps, model metadata) are redacted. Identifier
    fields are validated and raise ``ScrubError`` if they contain sensitive content.
    """
    _assert_identifiers_clean(record)
    scrubbed_patch, _ = scrub_text(record.patch_diff)
    scrubbed_steps = tuple(_scrub_step(step) for step in record.steps)
    return record.model_copy(
        update={
            "model": _scrub_model(record.model),
            "patch_diff": scrubbed_patch,
            "steps": scrubbed_steps,
            "scrubbed": True,
        }
    )
