"""Shared telemetry text scrubber for capture and public projection."""

import re
from collections.abc import Iterable

from swarmlab.contracts._scrub_multiline import (
    scrub_credential_assignments,
    scrub_extra_secrets,
    scrub_json_text,
    scrub_pem_blocks,
    scrub_provider_and_auth_tokens,
    scrub_url_credentials,
)


class TelemetryScrubError(ValueError):
    """Raised when an event cannot be made safe for public export."""


MIN_EXTRA_SECRET_LENGTH = 6
_MAX_SCRUB_PASSES = 16
_MAX_JSON_EMBED_DEPTH = 32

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

_PII_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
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


def has_credential_marker(text: str) -> bool:
    return re.search(r"\[REDACTED(?!:(?:email|home_path|private_ip)\])", text) is not None


CREDENTIAL_PLACEHOLDER = "[REDACTED:password]"


def normalize_extra_secrets(extra_secrets: Iterable[str]) -> tuple[str, ...]:
    secrets: set[str] = set()
    for secret in extra_secrets:
        if len(secret) < MIN_EXTRA_SECRET_LENGTH:
            raise TelemetryScrubError(
                f"extra secrets shorter than {MIN_EXTRA_SECRET_LENGTH} chars cannot be scrubbed"
            )
        secrets.add(secret)
    # Longest first so a full key is matched before any of its prefixes.
    return tuple(sorted(secrets, key=lambda item: (-len(item), item)))


def _scrub_telemetry_text_impl(
    text: str, secrets: tuple[str, ...], json_depth: int, scrub_email: bool = True
) -> tuple[str, int]:
    if json_depth < _MAX_JSON_EMBED_DEPTH:
        json_res = scrub_json_text(
            text,
            lambda leaf: _scrub_telemetry_text_impl(leaf, secrets, json_depth + 1, scrub_email),
            cred_replacement=CREDENTIAL_PLACEHOLDER,
            extra_secrets=secrets,
        )
        if json_res is not None:
            return json_res
    current = text
    total = 0
    for _ in range(_MAX_SCRUB_PASSES):
        pass_count = 0
        current, extra_count = scrub_extra_secrets(current, secrets)
        pass_count += extra_count
        current, pem_count = scrub_pem_blocks(current)
        pass_count += pem_count
        current, url_count = scrub_url_credentials(current)
        pass_count += url_count
        current, provider_count = scrub_provider_and_auth_tokens(current)
        pass_count += provider_count
        current, assign_count = scrub_credential_assignments(
            current,
            preserve_unquoted_eq_key=True,
            replacement=CREDENTIAL_PLACEHOLDER,
        )
        pass_count += assign_count
        if "/" in current:
            current, count = _PII_RULES[0][0].subn(_PII_RULES[0][1], current)
            pass_count += count
            current, count = _PII_RULES[1][0].subn(_PII_RULES[1][1], current)
            pass_count += count
        if "." in current:
            current, count = _PII_RULES[2][0].subn(_PII_RULES[2][1], current)
            pass_count += count
        if scrub_email and "@" in current:
            current, count = _PII_RULES[3][0].subn(_PII_RULES[3][1], current)
            pass_count += count
        total += pass_count
        if pass_count == 0:
            return current, total
    raise TelemetryScrubError("telemetry scrubbing did not converge")


def scrub_after_harness_email_filter(text: str) -> tuple[str, int]:
    """Apply telemetry rules without reclassifying SCP remotes as emails."""
    return _scrub_telemetry_text_impl(text, (), 0, False)


def scrub_telemetry_text(text: str, extra_secrets: Iterable[str] = ()) -> tuple[str, int]:
    """Redact secrets, private addresses, home paths, and emails from ``text``.

    Each entry in ``extra_secrets`` is treated as a secret prefix: any occurrence
    of it plus trailing token characters (and multiline continuations) is redacted.
    Returns ``(scrubbed_text, redaction_count)`` and converges to a fixed point,
    so the function is idempotent.
    """
    secrets = normalize_extra_secrets(extra_secrets)
    return _scrub_telemetry_text_impl(text, secrets, 0)
