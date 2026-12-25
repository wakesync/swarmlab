"""Shared linear-time credential normalizer, detector, and redactor for RLVR exports.

Both ``swarmlab.rlvr.trace_harvester`` and ``swarmlab.rlvr.corpus_bridge``
share this single source of truth so redaction and pre-publication detection
cannot disagree.

Invariants:
- Fail closed: once a credential, or the tag an earlier scrubber left in place of
  one, is found anywhere in a text field, the WHOLE field becomes ``[REDACTED]``.
  Nothing here tries to work out where a secret ends: concatenation, line
  continuations and unclosed quotes make that unanswerable without parsing every
  language. Email, home-path and private-IP tags do not trigger this.
- One exception: ``redact_secrets`` masks caller-supplied literal secrets in place,
  because their exact extent is known.
- Every detector runs in linear or strictly bounded time (fast-path guards, cached
  line bounds, bounded exemption inspection, linear-time scanners for URL userinfo
  and CLI flags).
- ``normalize_for_detection`` decodes standard JSON/string escapes including
  RFC 8259 ``\\/`` and ``\\uXXXX`` up to a fixed depth bound.
- Exemptions are strictly full-expression allowlists, never prefix skips.
- ``redact_secrets`` guarantees ``detect_credential(redact_secrets(s, extras), extras) is None``.
- Known live secret values can be loaded from file paths via
  ``load_secrets_from_files`` (refusing symlinks, non-regular files, short
  entries, invalid UTF-8, and oversized files) without leaking paths or values.
"""

from __future__ import annotations

import os
import re
import stat
from collections.abc import Sequence
from pathlib import Path
from typing import Final, cast

from swarmlab.contracts.secret_guard import REDACTED as REDACTED
from swarmlab.contracts.secret_guard import REDACTED_TAG_RE, clean_extras, matches_extra
from swarmlab.contracts.secret_guard import KeyClass as KeyClass
from swarmlab.contracts.secret_guard import classify_credential_key as classify_credential_key
from swarmlab.contracts.secret_guard import credential_key as credential_key
from swarmlab.contracts.secret_guard import detect_credential as detect_credential
from swarmlab.contracts.secret_guard import detect_in_object as detect_in_object
from swarmlab.contracts.secret_guard import normalize_for_detection as normalize_for_detection
from swarmlab.contracts.secret_guard import refuse_symlinks_in_path as refuse_symlinks_in_path
from swarmlab.harness.scrub import scrub_pii

_MAX_SECRET_FILE_BYTES: Final[int] = 1024 * 1024
_MIN_SECRET_FILE_ENTRY_LEN: Final[int] = 4


def redact_secrets(text: str, extra_secrets: Sequence[str] = ()) -> str:
    """Redact ``text`` for export: whole field on any credential, else mask in place.

    Any detected credential blanks the entire field to ``[REDACTED]``. Otherwise home
    paths, emails and literal ``extra_secrets`` (whose extent is known exactly) are
    masked in place. ``detect_credential(redact_secrets(text, extras), extras)`` is
    always ``None``.
    """
    # Check before masking extras: masking part of a longer secret could hide its shape.
    if detect_credential(text) is not None:
        return REDACTED
    extras = clean_extras(extra_secrets)
    current = text
    if extras:
        # Existing tags match first so an extra such as "RED" cannot corrupt them.
        alternatives = "|".join(re.escape(s) for s in extras)
        current = re.sub(REDACTED_TAG_RE.pattern + "|" + alternatives, REDACTED, current)
    current, _ = scrub_pii(current)
    current = REDACTED_TAG_RE.sub(REDACTED, current)
    # Masking can expose a new match, and escaped extras are only visible to the detector.
    if (extras or current != text) and detect_credential(current, extras) is not None:
        return REDACTED
    return current


def redact_context_field(text: str, extra_secrets: Sequence[str] = ()) -> str:
    """Redact a training context field (system, user, tool observation).

    Like ``redact_secrets``, except that a literal extra secret also blanks the field.
    """
    if matches_extra(text, clean_extras(extra_secrets)):
        return REDACTED
    return redact_secrets(text, extra_secrets)


def split_and_redact_prompt(
    raw_prompt: str,
    extra_secrets: Sequence[str] = (),
    *,
    split_index: int | None = None,
) -> tuple[str, str, bool]:
    """Split and redact a combined ``system + "\\n\\n" + user`` prompt safely.

    Runs ``detect_credential`` on the ORIGINAL combined prompt BEFORE splitting
    so a multiline secret or PGP private key block containing blank lines can
    never leak its body across the system/user boundary.

    Returns ``(redacted_system, redacted_user, had_separator)``.
    When ``had_separator`` is False, ``redacted_system`` is ``""`` and
    ``redacted_user`` holds the redacted full prompt.
    """
    whole_reason = detect_credential(raw_prompt, extra_secrets)
    verified_split = (
        type(split_index) is int
        and 0 <= split_index <= len(raw_prompt) - 2
        and raw_prompt[split_index : split_index + 2] == "\n\n"
    )
    if verified_split:
        idx = cast(int, split_index)
        raw_system = raw_prompt[:idx]
        raw_user = raw_prompt[idx + 2 :]
    else:
        raw_system, sep, raw_user = raw_prompt.partition("\n\n")
        if not sep:
            return "", redact_context_field(raw_prompt, extra_secrets), False

    # A secret in the system part may run on into the user part, because the boundary can
    # be guessed or crafted. A secret seen only in the full prompt spans the boundary.
    if detect_credential(raw_system, extra_secrets) is not None or (
        whole_reason is not None and detect_credential(raw_user, extra_secrets) is None
    ):
        return REDACTED, REDACTED, True

    return (
        redact_context_field(raw_system, extra_secrets),
        redact_context_field(raw_user, extra_secrets),
        True,
    )


def load_secrets_from_files(paths: Sequence[Path | str]) -> tuple[str, ...]:
    """Load exact-match secret strings (one per non-empty line) from file paths.

    Refuses symlinks, non-regular files (including FIFOs), invalid UTF-8,
    overly short entries (<4 chars), and oversized files. Never logs or
    includes file paths or contents in error messages.
    """
    secrets: list[str] = []
    for raw_path in paths:
        path = Path(raw_path)
        try:
            refuse_symlinks_in_path(path)
        except ValueError:
            raise ValueError("refusing symlink in secrets file path") from None
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        try:
            fd = os.open(path, flags)
        except OSError as exc:
            raise ValueError(f"unable to open secrets file: {exc.strerror or 'os error'}") from exc
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise ValueError("secrets file path is not a regular file")
            if st.st_size > _MAX_SECRET_FILE_BYTES:
                raise ValueError("secrets file exceeds maximum allowed size")
            chunks: list[bytes] = []
            total = 0
            while True:
                chunk = os.read(fd, 65_536)
                if not chunk:
                    break
                total += len(chunk)
                if total > _MAX_SECRET_FILE_BYTES:
                    raise ValueError("secrets file exceeds maximum allowed size")
                chunks.append(chunk)
        finally:
            os.close(fd)
        try:
            raw_text = b"".join(chunks).decode("utf-8")
        except UnicodeDecodeError:
            raise ValueError("secrets file must be valid UTF-8") from None
        for line in raw_text.splitlines():
            value = line.strip()
            if not value:
                continue
            if len(value) < _MIN_SECRET_FILE_ENTRY_LEN:
                raise ValueError(
                    f"secrets file contains entry shorter than minimum length ({_MIN_SECRET_FILE_ENTRY_LEN})"
                )
            secrets.append(value)
    return clean_extras(secrets)
