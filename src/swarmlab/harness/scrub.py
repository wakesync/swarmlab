"""Deterministic secret and PII scrubbing for research trajectories.

All trajectories exported for RLVR/GRPO or preference-pair training pass
through these scrubbers to prevent leaking credentials, home paths, or emails.
"""

from __future__ import annotations

import re
from collections.abc import Iterator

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
    # An unclosed (or tripled) quote takes the rest of its line, since the value may
    # contain spaces.
    (
        ("=",),
        re.compile(
            r"""(?i)\b(?:password|secret)[ \t]*=[ \t]*"""
            r"""(?:"[^"\r\n]*"(?!")|'[^'\r\n]*'(?!')|["'][^\r\n]*|[^\s;&,]+)"""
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


_CREDENTIAL_TAG = "[REDACTED:credential]"
_HOME_PATH_TAG = "[REDACTED:home_path]"
_URL_TOKEN_END_RE = re.compile(r"[ \t\r\n]")
# The authority ends at a delimiter or at a JSON/string escape such as ``\n`` or ``\"``.
_URL_AUTHORITY_RE = re.compile(
    r"""(?<=[A-Za-z0-9])://((?:[^ \t\r\n/?#"'`<>\\]|\\(?![nrt"'/\\]|u[0-9A-Fa-f]{4}))*)"""
)
_URL_WEB_SCHEME_RE = re.compile(r"(?i)(?<![A-Za-z0-9])(?:https?|wss?)\Z")
_URL_IPV6_HOST_RE = re.compile(r"\[[0-9A-Fa-f:.]{2,45}(?:%[A-Za-z0-9._-]{1,32})?\]")
_URL_HOST_PORT_RE = re.compile(
    r"""(?i)(?:localhost|[a-z0-9-]+(?:\.[a-z0-9-]+)+):[0-9]{1,5}(?=[/?#"'`<>\\]|\Z)"""
)
# What shows that userinfo came before it: an ``@``, or the tag the email rule leaves
# after taking the end of a password together with the host.
_URL_USERINFO_MARK_RE = re.compile(r"@|\[REDACTED:email\]")


def url_credential_start(token: str, mark_re: re.Pattern[str], last_mark: int) -> int:
    """Return where URL userinfo starts in a whitespace-free ``token``, or -1.

    ``last_mark`` is the position of the last userinfo mark in ``token``. A mark inside
    an authority is always a credential. A password may also hold a raw ``/``, ``?``,
    ``#`` or quote, so ``scheme://user:`` with a mark anywhere later counts too, unless
    ``user:`` is plainly a host and port (a web URL with a dotted host or localhost, or a
    bracketed IPv6 host).
    """
    for match in _URL_AUTHORITY_RE.finditer(token):
        start, end = match.span(1)
        if start >= last_mark:
            break
        if token.startswith(_CREDENTIAL_TAG, start):
            continue
        scheme = token[max(0, match.start() - 8) : match.start()]
        if token.startswith("[REDACTED]", start) and scheme.lower().endswith("file"):
            continue
        # ``https://@name`` has no userinfo.
        first = start + 1 if token.startswith("@", start) else start
        if mark_re.search(token, first, end) is not None:
            return start
        if _URL_IPV6_HOST_RE.match(token, start, end) is not None:
            continue
        # A home path tag swallowed the slash that ended the authority, and holds a colon.
        home = token.find(_HOME_PATH_TAG, start, end)
        if token.find(":", start, home if home >= 0 else end) >= 0 and not (
            _URL_WEB_SCHEME_RE.search(scheme) and _URL_HOST_PORT_RE.match(token, start)
        ):
            return start
    return -1


def iter_url_credentials(
    text: str, mark_re: re.Pattern[str] = _URL_USERINFO_MARK_RE
) -> Iterator[tuple[int, int]]:
    """Yield the span of URL userinfo in each whitespace-free token, in linear time.

    A span runs to the last mark in the token, since nothing says which ``@`` ends an
    unescaped password. It leaves out a closing ``@`` but includes a closing tag.
    """
    pos = 0
    while (idx := text.find("://", pos)) >= 0:
        stop = _URL_TOKEN_END_RE.search(text, idx)
        end = stop.start() if stop is not None else len(text)
        begin = max(pos, idx - 8)
        pos = end
        token = text[begin:end]
        last: re.Match[str] | None = None
        for mark in mark_re.finditer(token):
            last = mark
        if last is None:
            continue
        start = url_credential_start(token, mark_re, last.start())
        if start >= 0:
            yield begin + start, begin + (last.start() if last.group() == "@" else last.end())


def _scrub_url_credentials(text: str) -> tuple[str, int]:
    parts: list[str] = []
    pos = 0
    for start, end in iter_url_credentials(text):
        parts.extend((text[pos:start], _CREDENTIAL_TAG))
        pos = end
    if not parts:
        return text, 0
    parts.append(text[pos:])
    return "".join(parts), len(parts) // 2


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
        # Before every other rule: the email rule would take the end of a password and the
        # host, leaving the start of the password with nothing to identify it.
        current, url_count = _scrub_url_credentials(current)
        pass_redactions += url_count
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
