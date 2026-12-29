"""Deterministic secret and PII scrubbing for research trajectories.

All trajectories exported for RLVR/GRPO or preference-pair training pass
through these scrubbers to prevent leaking credentials, home paths, or emails.
"""

from __future__ import annotations

import re

from swarmlab.contracts import ModelInfo, ToolStep, TrajectoryRecord
from swarmlab.contracts._scrub_multiline import (
    CREDENTIAL_TAG,
    iter_url_credentials,
    scrub_credential_assignments,
    scrub_json_text,
    scrub_pem_blocks,
    scrub_provider_and_auth_tokens,
    scrub_url_credentials,
    url_credential_start,
)
from swarmlab.core.harness_grounding import redaction

__all__ = [
    "ScrubError",
    "assert_identifiers_clean",
    "iter_url_credentials",
    "redact_text",
    "scrub_pii",
    "scrub_text",
    "scrub_trajectory",
    "url_credential_start",
]


class ScrubError(ValueError):
    """Raised when a record cannot be made safe for export."""


_MAX_SCRUB_PASSES = 16
_MAX_JSON_EMBED_DEPTH = 32


_HOME_PATH_RE = re.compile(r"(?:/home|/Users)/[A-Za-z0-9._-]+(?=/|$|[\s\"'`),;:\]])")
# Domain ends at any non-alphanumeric boundary (unless continued by `.label`), so
# wrappers/suffixes like `_jane@example.com_`, `%3Cjane@example.com%3E`, and
# `jane@example.com_2026` are caught as a class rather than via per-char lists.
_EMAIL_DOMAIN_RE = re.compile(
    r"(?:[A-Za-z0-9-]{1,63}\.){1,10}[A-Za-z]{2,24}(?![A-Za-z0-9]|\.[A-Za-z0-9])"
)
_EMAIL_AT_RE = re.compile(r"@|%40")
_EMAIL_LOCAL_CHARS = frozenset(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789._%+-"
)
_EMAIL_LOCAL_START_CHARS = frozenset(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
)
_HEX_CHARS = frozenset("0123456789abcdefABCDEF")
# Decoded ASCII bytes allowed inside an email local part when percent-encoded
# (e.g. %2B for '+', %2E for '.'); any other %XX (such as %3C '<', %20 ' ',
# %3A ':', %22 '"') acts as a hard left delimiter.
_EMAIL_PERCENT_LOCAL_BYTES = frozenset(
    ord(ch) for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789._+-"
)
_GIT_SSH_REMOTE_PATH_RE = re.compile(r"[A-Za-z0-9._~-]{1,128}/[A-Za-z0-9._~/-]{1,256}")


def _is_git_ssh_remote(text: str, start: int, at: int, domain_end: int) -> bool:
    """Return True for SCP-style git SSH remotes like ``git@github.com:org/repo.git``."""
    return (
        text[start:at] == "git"
        and domain_end < len(text)
        and text[domain_end] == ":"
        and _GIT_SSH_REMOTE_PATH_RE.match(text, domain_end + 1) is not None
    )


def _scrub_emails(text: str) -> tuple[str, int]:
    """Linear-time email scrubbing supporting unbounded local parts.

    Intended behaviour for ``@`` in code and text:
    - Redacts standard and wrapped/delimited email addresses (including
      markdown underscores ``_jane@example.com_``, leading ellipses
      ``...jane@example.com``, URL-encoded angle brackets/delimiters
      ``%3Cjane@example.com%3E``, trailing underscore/tag suffixes
      ``jane@example.com_2026``, diff ``+``/``-`` prefixes, percent-encoded
      separators ``jane%40example.com``, and >64-char local parts).
    - Preserves ordinary non-email uses of ``@``:
      * Decorators / annotations (``@dataclass``, ``@pytest.mark.parametrize``):
        no local part before ``@``.
      * npm scopes (``@types/node``, ``@scope/pkg``): no local part before ``@``.
      * ``package@version`` specs (``lodash@4.17.21``, ``actions/checkout@v4``,
        ``pkg@1.0.0-alpha.1``): version suffix has no alphabetic ``.TLD``.
      * SCP-style git SSH remotes (``git@github.com:org/repo.git``): explicit
        narrow carve-out for ``git@<domain>:<owner>/<repo>`` only; personal
        usernames (``alice@example.com:org/repo``) and bare ``git@example.com``
        are still redacted.

    Runs in strictly linear O(N) time by anchoring on ``@`` or ``%40``, using disjoint
    character classes in the bounded domain regex, and advancing ``scan_floor``
    monotonically so each character is inspected O(1) times.
    """
    if "@" not in text and "%40" not in text:
        return text, 0
    parts: list[str] = []
    out_pos = 0
    scan_floor = 0
    pos = 0
    count = 0
    while True:
        at_m = _EMAIL_AT_RE.search(text, pos)
        if at_m is None:
            break
        at, at_end = at_m.span()
        domain_m = _EMAIL_DOMAIN_RE.match(text, at_end)
        if domain_m is None:
            scan_floor = at_end
            pos = at_end
            continue
        domain = domain_m.group(0)
        if any(lbl.startswith("-") or lbl.endswith("-") for lbl in domain.split(".")):
            scan_floor = at_end
            pos = at_end
            continue
        i = at - 1
        start = -1
        while i >= scan_floor and text[i] in _EMAIL_LOCAL_CHARS:
            ch = text[i]
            # Stop on consecutive dots (`..`), which cannot appear inside a
            # dot-atom local part (handles `...jane@example.com`, `a..b@x.com`).
            if ch == "." and i > scan_floor and text[i - 1] == ".":
                start = i + 1
                break
            # Stop on URL percent-encoded delimiters (%3C '<', %20 ' ', %3A ':',
            # %22 '"', etc.) while keeping encoded local chars (%2B '+', %2E '.').
            if ch == "%" and i + 2 < at and text[i + 1] in _HEX_CHARS and text[i + 2] in _HEX_CHARS:
                decoded = int(text[i + 1 : i + 3], 16)
                if decoded not in _EMAIL_PERCENT_LOCAL_BYTES:
                    start = i + 3
                    break
            i -= 1
        if start < 0:
            start = i + 1
        # Trim leading wrapper/punctuation characters (_, ., +, -, %) until the
        # first alphanumeric local-part start character.
        while start < at and text[start] not in _EMAIL_LOCAL_START_CHARS:
            start += 1
        if start < at:
            if _is_git_ssh_remote(text, start, at, domain_m.end()):
                scan_floor = domain_m.end()
                pos = domain_m.end()
                continue
            parts.append(text[out_pos:start])
            parts.append("[REDACTED:email]")
            out_pos = domain_m.end()
            scan_floor = out_pos
            pos = out_pos
            count += 1
        else:
            scan_floor = at_end
            pos = at_end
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
        if "@" in current or "%40" in current:
            current, c = _scrub_emails(current)
            pass_count += c
        total += pass_count
        if pass_count == 0:
            return current, total
    raise ScrubError("PII scrubbing did not converge to a fixed point")


def _scrub_text_impl(text: str, json_depth: int) -> tuple[str, int]:
    if json_depth < _MAX_JSON_EMBED_DEPTH:
        json_res = scrub_json_text(
            text,
            lambda leaf: _scrub_text_impl(leaf, json_depth + 1),
            cred_replacement=CREDENTIAL_TAG,
        )
        if json_res is not None:
            return json_res
    current = text
    total_redactions = 0
    # Iterate to a fixed point so scrub_text(scrub_text(s)) == scrub_text(s) holds even
    # when one redaction exposes a new match for an earlier rule.
    for _ in range(_MAX_SCRUB_PASSES):
        pass_redactions = 0
        current, pem_count = scrub_pem_blocks(current)
        pass_redactions += pem_count
        # Before every other rule: the email rule would take the end of a password and the
        # host, leaving the start of the password with nothing to identify it.
        current, url_count = scrub_url_credentials(current)
        pass_redactions += url_count
        current, provider_count = scrub_provider_and_auth_tokens(current)
        pass_redactions += provider_count
        current, assign_count = scrub_credential_assignments(current)
        pass_redactions += assign_count
        if "/home/" in current or "/Users/" in current:
            current, home_count = _HOME_PATH_RE.subn("[REDACTED:home_path]", current)
            pass_redactions += home_count
        current, email_count = _scrub_emails(current)
        pass_redactions += email_count
        total_redactions += pass_redactions
        if pass_redactions == 0:
            return current, total_redactions
    raise ScrubError("Scrubbing did not converge to a fixed point")


def scrub_text(text: str) -> tuple[str, int]:
    """Deterministically redact secrets, home paths, and emails from text.

    Returns ``(scrubbed_text, redaction_count)``. Calling this function on
    already-scrubbed text is idempotent and yields ``redaction_count == 0``.
    """
    return _scrub_text_impl(text, 0)


def redact_text(text: str) -> str:
    """Free text as it may be exported: redacted if the scrubber found anything."""
    clean, hits = scrub_text(text)
    return text if redaction(True, hits, clean != text) == "keep" else clean


def _scrub_step(step: ToolStep) -> ToolStep:
    from swarmlab.harness.reasoning import safe_reasoning

    return step.model_copy(
        update={
            "tool_name": redact_text(step.tool_name),
            "reasoning_content": safe_reasoning(step.reasoning_content),
            "input_summary": redact_text(step.input_summary),
            "output_summary": redact_text(step.output_summary),
        }
    )


def _scrub_model(model: ModelInfo) -> ModelInfo:
    return model.model_copy(
        update={"family": redact_text(model.family), "model_name": redact_text(model.model_name)}
    )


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


def assert_identifiers_clean(record: TrajectoryRecord) -> None:
    """Raise ``ScrubError`` if an identifier holds something the scrubber would change."""
    for field_name in _IDENTIFIER_FIELDS:
        value = getattr(record, field_name)
        if not isinstance(value, str):
            raise ScrubError(f"Trajectory field {field_name} must be a string")
        cleaned, count = scrub_text(value)
        if redaction(False, count, cleaned != value) == "refuse":
            raise ScrubError(f"Trajectory field {field_name} contains sensitive content")
    for field_name in _OPTIONAL_IDENTIFIER_FIELDS:
        value = getattr(record, field_name)
        if value is None:
            continue
        if not isinstance(value, str):
            raise ScrubError(f"Trajectory field {field_name} must be a string or None")
        cleaned, count = scrub_text(value)
        if redaction(False, count, cleaned != value) == "refuse":
            raise ScrubError(f"Trajectory field {field_name} contains sensitive content")


def scrub_trajectory(record: TrajectoryRecord) -> TrajectoryRecord:
    """Return a copy of ``record`` with every exported text field scrubbed.

    Free-text fields (patch_diff, steps, model metadata) are redacted. Identifier
    fields are validated and raise ``ScrubError`` if they contain sensitive content.
    """
    assert_identifiers_clean(record)
    scrubbed_steps = tuple(_scrub_step(step) for step in record.steps)
    return record.model_copy(
        update={
            "model": _scrub_model(record.model),
            "patch_diff": redact_text(record.patch_diff),
            "steps": scrubbed_steps,
            "scrubbed": True,
        }
    )
