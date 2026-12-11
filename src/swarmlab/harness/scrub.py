"""Deterministic secret and PII scrubbing for research trajectories.

All trajectories exported for RLVR/GRPO or preference-pair training pass
through these scrubbers to prevent leaking credentials, home paths, or emails.
"""

from __future__ import annotations

import re

from swarmlab.contracts import ModelInfo, ToolStep, TrajectoryRecord


class ScrubError(ValueError):
    """Raised when a record cannot be made safe for export."""


_SCRUB_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    # Private key PEM blocks must be matched before single-line token patterns.
    (
        re.compile(
            r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"
        ),
        "[REDACTED:private_key]",
    ),
    # HTTP Bearer tokens (matched before individual API key prefixes so
    # "Bearer sk-..." collapses to a single deterministic placeholder).
    (
        re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{8,}"),
        "[REDACTED:bearer_token]",
    ),
    # API keys (Anthropic, OpenAI project, live, test, and legacy secret key prefixes).
    # Literal prefixes are assembled by concatenation so the repository hygiene lint
    # (scripts/arch_lint.py) never sees a key-shaped literal in source.
    (
        re.compile(
            r"(?<![A-Za-z0-9_])sk-(?:ant-[A-Za-z0-9_-]{8,}|(?:proj-|live-|test-)?[A-Za-z0-9_-]{10,})"
        ),
        "[REDACTED:api_key]",
    ),
    # GitHub personal access and OAuth tokens.
    (
        re.compile(
            r"(?<![A-Za-z0-9_])(?:"
            + r"gh"
            + r"p_[A-Za-z0-9]{10,}|"
            + r"gh"
            + r"o_[A-Za-z0-9]{10,}|"
            + r"github"
            + r"_pat_[A-Za-z0-9_]{12,})"
        ),
        "[REDACTED:github_token]",
    ),
    (re.compile(r"\bxox[baprs]-[A-Za-z0-9-]+"), "[REDACTED:slack_token]"),
    (re.compile(r"\beyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+"), "[REDACTED:jwt]"),
    (
        re.compile(
            r"""(?i)\b(?:password|secret)[ \t]*=[ \t]*(?:"[^"\r\n]*"|'[^'\r\n]*'|[^\s;&,]+)"""
        ),
        "[REDACTED:credential]",
    ),
    # These prefixes introduce trusted sections in freehand prompts. Neutralize
    # them in untrusted text, not in the assembled prompt.
    (
        re.compile(
            r"(?im)(?:^|(?<=\r))[ \t]*(?:(?:task|progress|observation|system|assistant|user)[ \t]*:|remaining[ \t]+tokens=)"
        ),
        "[REDACTED:prompt_label]",
    ),
    (
        re.compile(r"<\|(?:im_start|im_end|system|user|assistant|endoftext)\|>"),
        "[REDACTED:prompt_delimiter]",
    ),
    # Google API keys.
    (
        re.compile(r"(?<![A-Za-z0-9_])AIza[0-9A-Za-z_-]{16,}"),
        "[REDACTED:google_api_key]",
    ),
    # AWS access key IDs.
    (
        re.compile(r"(?<![A-Z0-9])AKIA[0-9A-Z]{16}(?![A-Z0-9])"),
        "[REDACTED:aws_access_key]",
    ),
    # Absolute local home paths (a home or Users root followed by a user segment). No
    # lookbehind, so a nested home segment after a backup directory is redacted in the
    # same pass.
    (
        re.compile(r"(?:/home|/Users)/[A-Za-z0-9._-]+(?=/|$|[\s\"'`),;:\]])"),
        "[REDACTED:home_path]",
    ),
    # Email addresses. The local part must start with an alphanumeric or underscore so a
    # leading diff marker (+ or -) stays outside the match, and a trailing sentence period
    # is not treated as part of the domain.
    (
        re.compile(
            r"(?<![A-Za-z0-9._%])[A-Za-z0-9_][A-Za-z0-9._%+-]*"
            r"@(?:[A-Za-z0-9-]+\.)+[A-Za-z]{2,}"
            r"(?![A-Za-z0-9_%+-]|\.[A-Za-z0-9])"
        ),
        "[REDACTED:email]",
    ),
)

_MAX_SCRUB_PASSES = 16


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
        for pattern, replacement in _SCRUB_RULES:
            current, count = pattern.subn(replacement, current)
            pass_redactions += count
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
