"""Deterministic secret and PII scrubbing for research trajectories.

All trajectories exported for RLVR/GRPO or preference-pair training pass
through these scrubbers to prevent leaking credentials, home paths, or emails.
"""

from __future__ import annotations

import re

from swarmlab.contracts import ToolStep, TrajectoryRecord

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
    # API keys (sk-ant-..., sk-proj-..., sk-...).
    (
        re.compile(
            r"(?<![A-Za-z0-9_-])sk-(?:ant-[A-Za-z0-9_-]{8,}|(?:proj-|live-|test-)?[A-Za-z0-9_-]{10,})"
        ),
        "[REDACTED:api_key]",
    ),
    # GitHub personal access and OAuth tokens.
    (
        re.compile(
            r"(?<![A-Za-z0-9_])(?:ghp_[A-Za-z0-9]{10,}|gho_[A-Za-z0-9]{10,}|github_pat_[A-Za-z0-9_]{12,})"
        ),
        "[REDACTED:github_token]",
    ),
    # Google API keys.
    (
        re.compile(r"(?<![A-Za-z0-9_-])AIza[0-9A-Za-z_-]{16,}"),
        "[REDACTED:google_api_key]",
    ),
    # AWS access key IDs.
    (
        re.compile(r"(?<![A-Z0-9])AKIA[0-9A-Z]{16}(?![A-Z0-9])"),
        "[REDACTED:aws_access_key]",
    ),
    # Absolute local home paths (/home/<user>/, /Users/<user>/).
    (
        re.compile(r"(?<![A-Za-z0-9_.-])(?:/home|/Users)/[A-Za-z0-9._-]+(?=/|$|[\s\"'`),;:])"),
        "[REDACTED:home_path]",
    ),
    # Email addresses.
    (
        re.compile(
            r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}(?![A-Za-z0-9._%+-])"
        ),
        "[REDACTED:email]",
    ),
)


def scrub_text(text: str) -> tuple[str, int]:
    """Deterministically redact secrets, home paths, and emails from text.

    Returns ``(scrubbed_text, redaction_count)``. Calling this function on
    already-scrubbed text is idempotent and yields ``redaction_count == 0``.
    """
    current = text
    total_redactions = 0
    for pattern, replacement in _SCRUB_RULES:
        current, count = pattern.subn(replacement, current)
        total_redactions += count
    return current, total_redactions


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


def scrub_trajectory(record: TrajectoryRecord) -> TrajectoryRecord:
    """Return a copy of ``record`` with patch_diff and all steps scrubbed."""
    scrubbed_patch, _ = scrub_text(record.patch_diff)
    scrubbed_steps = tuple(_scrub_step(step) for step in record.steps)
    return record.model_copy(
        update={
            "patch_diff": scrubbed_patch,
            "steps": scrubbed_steps,
            "scrubbed": True,
        }
    )
