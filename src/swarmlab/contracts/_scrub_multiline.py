"""Shared linear-time multiline secret scrubbing primitives.

Lives in Layer 0 (``swarmlab.contracts``) with stdlib-only dependencies so both
``swarmlab.harness.scrub`` and ``swarmlab.telemetry.scrubber`` share one
single-pass O(N) multiline redaction engine without widening layer imports.

Every scanner maintains monotone scan cursors and bounded/cached lookahead so
pathological ~1 MiB inputs (repeated comments, unclosed quotes, repeated PEM
headers, repeated URL schemes) scale strictly linearly.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterator, Sequence
from typing import Final, NoReturn

CREDENTIAL_TAG: Final[str] = "[REDACTED:credential]"
HOME_PATH_TAG: Final[str] = "[REDACTED:home_path]"
PRIVATE_KEY_TAG: Final[str] = "[REDACTED:private_key]"

_MAX_SINGLE_QUOTE_SPAN_LINES: Final[int] = 64

# ------------------------------------------------------------------ PEM blocks

_PEM_BEGIN_RE: Final[re.Pattern[str]] = re.compile(
    r"(?i)-----" + r"BEGIN[ \t]+[A-Za-z0-9 -]{0,80}PRIVATE[ \t]+KEY(?:[ \t]+BLOCK)?-----"
)
_PEM_END_RE: Final[re.Pattern[str]] = re.compile(
    r"(?i)-----" + r"END[ \t]+[A-Za-z0-9 -]{0,80}PRIVATE[ \t]+KEY(?:[ \t]+BLOCK)?-----"
)
_PEM_ARMOR_HEADER_RE: Final[re.Pattern[str]] = re.compile(
    r"^(?:Proc-Type|DEK-Info|Version|Comment|Hash|Charset|MessageID):[ \t]*\S",
    re.IGNORECASE,
)
_PEM_BASE64_LINE_RE: Final[re.Pattern[str]] = re.compile(
    r"^(?:=[A-Za-z0-9+/]{4}|[A-Za-z0-9+/=_-]{4,})[ \t\\'\"]*$"
)
_CONTROL_FLOW_KEYWORDS: Final[frozenset[str]] = frozenset(
    {
        "and",
        "as",
        "case",
        "class",
        "def",
        "del",
        "elif",
        "enum",
        "except",
        "fn",
        "for",
        "from",
        "if",
        "impl",
        "import",
        "in",
        "is",
        "match",
        "not",
        "or",
        "struct",
        "trait",
        "while",
        "with",
    }
)
_LINE_CONTROL_FLOW_KEYWORDS: Final[frozenset[str]] = frozenset(
    {
        "async",
        "case",
        "class",
        "def",
        "elif",
        "except",
        "for",
        "if",
        "match",
        "while",
        "with",
    }
)
_CODE_KEYWORDS: Final[frozenset[str]] = frozenset(
    {
        "and",
        "as",
        "assert",
        "async",
        "await",
        "break",
        "case",
        "catch",
        "class",
        "const",
        "continue",
        "def",
        "default",
        "del",
        "do",
        "elif",
        "else",
        "end",
        "enum",
        "except",
        "export",
        "false",
        "finally",
        "fn",
        "for",
        "from",
        "function",
        "global",
        "if",
        "impl",
        "import",
        "in",
        "is",
        "let",
        "loop",
        "match",
        "mod",
        "mut",
        "new",
        "nil",
        "none",
        "nonlocal",
        "not",
        "null",
        "or",
        "pass",
        "pub",
        "raise",
        "return",
        "self",
        "static",
        "struct",
        "super",
        "switch",
        "this",
        "throw",
        "trait",
        "true",
        "try",
        "type",
        "undefined",
        "use",
        "var",
        "void",
        "where",
        "while",
        "with",
        "yield",
    }
)


def _strip_diff_and_ws(line: str) -> str:
    s = line
    if s and s[0] in "+-" and not s.startswith(("+++", "---")):
        s = s[1:]
    return s.strip()


def _is_pem_body_line(line: str) -> bool:
    stripped = _strip_diff_and_ws(line)
    if not stripped:
        return False
    if _PEM_ARMOR_HEADER_RE.match(stripped) is not None:
        return True
    if stripped.lower() in _CODE_KEYWORDS:
        return False
    return _PEM_BASE64_LINE_RE.match(stripped) is not None


def _consume_unclosed_pem_body(text: str, start: int) -> int:
    """Consume contiguous PEM armor/base64 lines after an unclosed BEGIN header."""
    n = len(text)
    nl = text.find("\n", start)
    same_end = n if nl < 0 else nl
    rest = text[start:same_end]
    next_begin = _PEM_BEGIN_RE.search(rest)
    if next_begin is not None:
        end = start + next_begin.start()
        while end > start and text[end - 1] in " \t":
            end -= 1
        return end
    cur = same_end
    if cur > start and text[cur - 1] == "\r":
        cur -= 1
    if nl < 0:
        return cur
    pos = nl + 1
    while pos < n:
        probe = pos
        blanks = 0
        while probe < n and blanks < 2:
            p_nl = text.find("\n", probe)
            p_end = n if p_nl < 0 else p_nl
            if _strip_diff_and_ws(text[probe:p_end]):
                break
            blanks += 1
            probe = n if p_nl < 0 else p_nl + 1
        if probe >= n:
            break
        p_nl = text.find("\n", probe)
        p_end = n if p_nl < 0 else p_nl
        line = text[probe:p_end]
        if _PEM_BEGIN_RE.search(line) is not None:
            break
        if not _is_pem_body_line(line):
            break
        cur = p_end - 1 if p_end > probe and text[p_end - 1] == "\r" else p_end
        if p_nl < 0:
            break
        pos = p_nl + 1
    return cur


def _scrub_orphan_pem_ends(text: str) -> tuple[str, int]:
    """Redact orphan PEM END markers and immediately preceding base64 lines in O(N)."""
    if "-----END " not in text and "-----end " not in text and "PRIVATE KEY" not in text:
        return text, 0
    parts: list[str] = []
    out_pos = 0
    pos = 0
    count = 0
    while True:
        end_m = _PEM_END_RE.search(text, pos)
        if end_m is None:
            break
        block_start = end_m.start()
        line_start = text.rfind("\n", out_pos, block_start)
        line_start = out_pos if line_start < 0 else line_start + 1
        if not _strip_diff_and_ws(text[line_start:block_start]):
            scan_end = line_start
            while scan_end > out_pos:
                prev_nl = scan_end - 1
                prev_start = text.rfind("\n", out_pos, prev_nl)
                prev_start = out_pos if prev_start < 0 else prev_start + 1
                prev_line = text[prev_start:prev_nl]
                if not _is_pem_body_line(prev_line):
                    break
                block_start = prev_start
                scan_end = prev_start
        parts.append(text[out_pos:block_start])
        parts.append(PRIVATE_KEY_TAG)
        out_pos = end_m.end()
        pos = out_pos
        count += 1
    if count == 0:
        return text, 0
    parts.append(text[out_pos:])
    return "".join(parts), count


def scrub_pem_blocks(text: str) -> tuple[str, int]:
    """Linear-time PEM/PGP private key redaction (closed, unclosed, and orphan-END)."""
    if "PRIVATE KEY" not in text and "private key" not in text:
        return text, 0
    parts: list[str] = []
    pos = 0
    count = 0
    has_end = True
    while True:
        begin = _PEM_BEGIN_RE.search(text, pos)
        if begin is None:
            break
        end: re.Match[str] | None = None
        if has_end:
            end = _PEM_END_RE.search(text, begin.end())
            if end is None:
                has_end = False
        parts.append(text[pos : begin.start()])
        parts.append(PRIVATE_KEY_TAG)
        pos = end.end() if end is not None else _consume_unclosed_pem_body(text, begin.end())
        count += 1
    if count:
        parts.append(text[pos:])
        current = "".join(parts)
    else:
        current = text
    current, orphan_count = _scrub_orphan_pem_ends(current)
    return current, count + orphan_count


# ------------------------------------------------------------------ URL creds

_URL_TOKEN_END_RE: Final[re.Pattern[str]] = re.compile(r"[ \t\r\n]")
# The authority ends at a delimiter or at a JSON/string escape such as ``\n`` or ``\"``.
_URL_AUTHORITY_RE: Final[re.Pattern[str]] = re.compile(
    r"""(?<=[A-Za-z0-9])://((?:[^ \t\r\n/?#"'`<>\\]|\\(?![nrt"'/\\]|u[0-9A-Fa-f]{4}))*)"""
)
_URL_WEB_SCHEME_RE: Final[re.Pattern[str]] = re.compile(r"(?i)(?<![A-Za-z0-9])(?:https?|wss?)\Z")
_URL_IPV6_HOST_RE: Final[re.Pattern[str]] = re.compile(
    r"\[[0-9A-Fa-f:.]{2,45}(?:%[A-Za-z0-9._-]{1,32})?\]"
)
_URL_HOST_PORT_RE: Final[re.Pattern[str]] = re.compile(
    r"""(?i)(?:localhost|[a-z0-9-]+(?:\.[a-z0-9-]+)+):[0-9]{1,5}(?=[/?#"'`<>\\]|\Z)"""
)
_URL_USERINFO_MARK_RE: Final[re.Pattern[str]] = re.compile(r"@|\[REDACTED:email\]")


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
        if token.startswith(CREDENTIAL_TAG, start):
            continue
        scheme = token[max(0, match.start() - 8) : match.start()]
        if token.startswith("[REDACTED]", start) and scheme.lower().endswith("file"):
            continue
        first = start + 1 if token.startswith("@", start) else start
        if mark_re.search(token, first, end) is not None:
            return start
        if _URL_IPV6_HOST_RE.match(token, start, end) is not None:
            continue
        home = token.find(HOME_PATH_TAG, start, end)
        if token.find(":", start, home if home >= 0 else end) >= 0 and not (
            _URL_WEB_SCHEME_RE.search(scheme) and _URL_HOST_PORT_RE.match(token, start)
        ):
            return start
    return -1


def _url_multiline_auth_start(token: str) -> int:
    """Return authority start if ``token`` has ``scheme://user:`` without web host:port."""
    for match in _URL_AUTHORITY_RE.finditer(token):
        start, end = match.span(1)
        if token.startswith(CREDENTIAL_TAG, start):
            continue
        if _URL_IPV6_HOST_RE.match(token, start, end) is not None:
            continue
        scheme = token[max(0, match.start() - 8) : match.start()]
        home = token.find(HOME_PATH_TAG, start, end)
        if token.find(":", start, home if home >= 0 else end) >= 0 and not (
            _URL_WEB_SCHEME_RE.search(scheme) and _URL_HOST_PORT_RE.match(token, start)
        ):
            return start
    return -1


def _scan_multiline_url_mark(
    text: str,
    token_end: int,
    token: str,
    begin: int,
    mark_re: re.Pattern[str],
    state: _ScanState,
) -> tuple[int, int] | None:
    """Check whether a ``scheme://user:`` token continues onto later lines into a mark.

    Stops at the next ``://`` or non-continuation line so every char is visited O(1) times.
    """
    n = len(text)
    has_backslash = token.endswith("\\") and (token_end < n and text[token_end] in ("\r", "\n"))
    lstart = state.line_start_at(begin)
    enclosing_quote = _open_quote_before(text, lstart, begin)
    if enclosing_quote is None:
        scheme_pos = token.find("://")
        if scheme_pos > 0:
            enclosing_quote = _open_quote_before(text, begin, begin + scheme_pos)
    if not has_backslash and enclosing_quote is None:
        return None

    next_scheme = state.next_delim("://", token_end)
    scan_limit = min(n, next_scheme)

    if has_backslash:
        cur = token_end
        while cur < scan_limit:
            if text[cur] == "\r" and cur + 1 < scan_limit and text[cur + 1] == "\n":
                cur += 2
            elif text[cur] == "\n":
                cur += 1
            else:
                break
            if cur < scan_limit and text[cur] in "+-" and not text.startswith(("+++", "---"), cur):
                cur += 1
            while cur < scan_limit and text[cur] in " \t":
                cur += 1
            stop = _URL_TOKEN_END_RE.search(text, cur, scan_limit)
            part_end = stop.start() if stop is not None else scan_limit
            cur = part_end
            if not (cur > 0 and text[cur - 1] == "\\" and cur < scan_limit and text[cur] in "\r\n"):
                break
        region_end = cur
    else:
        assert enclosing_quote is not None
        qlen = len(enclosing_quote)
        close_in_token = token.rfind(enclosing_quote)
        scheme_pos = token.find("://")
        if close_in_token > scheme_pos:
            quote_end = begin + close_in_token + qlen
            region_end = state.extend_quoted_concat(
                quote_end,
                enclosing_quote,
                keep_closing_quote=False,
                limit=scan_limit,
            )
            if region_end == quote_end:
                return None
        else:
            le = min(state.line_end_at(token_end), scan_limit)
            close_pos = state.find_closing_quote(enclosing_quote, le, limit=scan_limit)
            if close_pos < 0:
                return None
            region_end = close_pos + qlen

    if region_end <= token_end:
        return None
    last: re.Match[str] | None = None
    for m in mark_re.finditer(text, token_end, region_end):
        last = m
    if last is None:
        return None
    mark_end = last.start() if last.group() == "@" else last.end()
    return mark_end, region_end


def iter_url_credentials(
    text: str, mark_re: re.Pattern[str] = _URL_USERINFO_MARK_RE
) -> Iterator[tuple[int, int]]:
    """Yield the span of URL userinfo in single-line and multiline URLs in O(N) time.

    A span runs to the last mark in the token, since nothing says which ``@`` ends an
    unescaped password. It leaves out a closing ``@`` but includes a closing tag.
    """
    if "://" not in text:
        return
    pos = 0
    state: _ScanState | None = None
    has_multiline_mark: bool | None = None
    while (idx := text.find("://", pos)) >= 0:
        stop = _URL_TOKEN_END_RE.search(text, idx)
        end = stop.start() if stop is not None else len(text)
        begin = max(pos, idx - 8)
        pos = end
        token = text[begin:end]
        last: re.Match[str] | None = None
        for mark in mark_re.finditer(token):
            last = mark
        if last is not None:
            start = url_credential_start(token, mark_re, last.start())
            if start >= 0:
                yield begin + start, begin + (last.start() if last.group() == "@" else last.end())
            continue
        if has_multiline_mark is None:
            has_multiline_mark = mark_re.search(text, end) is not None
        if not has_multiline_mark:
            continue
        auth_start = _url_multiline_auth_start(token)
        if auth_start < 0:
            continue
        if state is None:
            state = _ScanState(text)
        found = _scan_multiline_url_mark(text, end, token, begin, mark_re, state)
        if found is not None:
            mark_end, region_end = found
            yield begin + auth_start, mark_end
            pos = max(pos, region_end)


def scrub_url_credentials(text: str) -> tuple[str, int]:
    """Redact single-line and multiline URL userinfo credentials in O(N) time."""
    if "://" not in text:
        return text, 0
    parts: list[str] = []
    pos = 0
    for start, end in iter_url_credentials(text):
        parts.extend((text[pos:start], CREDENTIAL_TAG))
        pos = end
    if not parts:
        return text, 0
    parts.append(text[pos:])
    return "".join(parts), len(parts) // 2


# ------------------------------------------------------------------ Scan state

_STR_PREFIX_RE: Final[re.Pattern[str]] = re.compile(r"(?i)(?:rb|br|rf|fr|[rbuft])(?=['\"])")
_INLINE_KEY_VAL_RE: Final[re.Pattern[str]] = re.compile(
    r"""^[ \t]*(["']?)[A-Za-z_][A-Za-z0-9_.-]{0,63}\1[ \t]*(?::(?!=|:)|=(?!=)|:=)"""
)
_INLINE_KEY_VAL_AT_RE: Final[re.Pattern[str]] = re.compile(
    r"""(["']?)[A-Za-z_][A-Za-z0-9_.-]{0,63}\1[ \t]*(?::(?!=|:)|=(?!=)|:=)"""
)
_FIRST_WORD_RE: Final[re.Pattern[str]] = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_DENSE_SECRET_TAIL_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9._~+/-]{8,}={0,2}$")
_UNCLOSED_ASSIGN_LINE_RE: Final[re.Pattern[str]] = re.compile(
    r"""[A-Za-z_][A-Za-z0-9_-]{0,63}["']?[ \t]*(?::(?!=|:)|=(?!=)|:=)[ \t]*(?:rb|br|rf|fr|[rbuft])?["']""",
    re.IGNORECASE,
)


def _count_unescaped_quote(line: str, quote: str) -> tuple[int, int]:
    """Return ``(count, first_pos)`` of unescaped single-char ``quote`` in ``line``."""
    count = 0
    first = -1
    i = 0
    n = len(line)
    while i < n:
        ch = line[i]
        if ch == "\\":
            i += 2
            continue
        if ch == quote:
            if first < 0:
                first = i
            count += 1
        i += 1
    return count, first


def _open_quote_before(text: str, start: int, end: int) -> str | None:
    """Return the active unclosed quote delimiter in ``text[start:end]``, or None."""
    i = start
    active: str | None = None
    while i < end:
        ch = text[i]
        if active is not None:
            if ch == "\\":
                i += 2
                continue
            if len(active) == 3:
                if text.startswith(active, i):
                    active = None
                    i += 3
                    continue
            elif ch == active:
                active = None
            i += 1
            continue
        if ch in ('"', "'"):
            if i + 2 < end and text[i + 1] == ch and text[i + 2] == ch:
                active = ch * 3
                i += 3
                continue
            active = ch
        elif ch == "`":
            active = "`"
        i += 1
    return active


def _find_same_line_close(text: str, start: int, line_end: int, quote: str) -> int:
    """Return index of closing ``quote`` in ``text[start:line_end]``, or -1."""
    qlen = len(quote)
    i = start
    while i < line_end:
        ch = text[i]
        if ch == "\\":
            i += 2
            continue
        if qlen == 3:
            if i + 3 <= line_end and text.startswith(quote, i):
                return i
        elif ch == quote:
            return i
        i += 1
    return -1


class _ScanState:
    """Monotone-cached scanner for strictly O(N) multiline continuation lookahead."""

    __slots__ = (
        "_blank_run",
        "_comment_run",
        "_cur_lend",
        "_cur_lstart",
        "_delim_cache",
        "_first_word_cache",
        "_indent_cache",
        "_kv_header_cache",
        "n",
        "text",
    )

    def __init__(self, text: str) -> None:
        self.text = text
        self.n = len(text)
        self._cur_lstart = 0
        self._cur_lend = -1
        self._indent_cache: tuple[int, str, int, int] = (-1, "", 0, 0)
        self._first_word_cache: tuple[int, str] = (-1, "")
        self._kv_header_cache: tuple[int, int, int] = (-1, 0, -1)
        self._delim_cache: dict[str, tuple[int, int]] = {}
        self._blank_run: tuple[int, int] = (0, 0)
        self._comment_run: tuple[int, int] = (0, 0)

    def next_delim(self, delim: str, pos: int) -> int:
        c_from, c_pos = self._delim_cache.get(delim, (self.n + 1, -1))
        if c_from <= pos <= c_pos:
            return c_pos
        found = self.text.find(delim, pos)
        res = found if found >= 0 else self.n
        self._delim_cache[delim] = (pos, res)
        return res

    def line_start_at(self, pos: int) -> int:
        if self._cur_lstart <= pos <= self._cur_lend:
            return self._cur_lstart
        if pos > self._cur_lend:
            search_from = 0 if self._cur_lend < 0 else self._cur_lend
            nl = self.text.rfind("\n", search_from, pos)
            lstart = self._cur_lstart if nl < 0 else nl + 1
        else:
            nl = self.text.rfind("\n", 0, pos)
            lstart = 0 if nl < 0 else nl + 1
        self._cur_lstart = lstart
        self._cur_lend = self.line_end_at(lstart)
        return lstart

    def line_end_at(self, pos: int) -> int:
        return self.next_delim("\n", pos)

    def line_indent(self, lstart: int) -> tuple[str, int, int]:
        c_lstart, c_diff, c_indent, c_pos = self._indent_cache
        if c_lstart == lstart:
            return c_diff, c_indent, c_pos
        text = self.text
        n = self.n
        pos = lstart
        diff = ""
        if pos < n and text[pos] in "+-" and not text.startswith(("+++", "---"), pos):
            diff = text[pos]
            pos += 1
        indent = 0
        while pos < n and text[pos] in " \t":
            indent += 4 if text[pos] == "\t" else 1
            pos += 1
        self._indent_cache = (lstart, diff, indent, pos)
        return diff, indent, pos

    def line_first_word(self, lstart: int) -> str:
        c_lstart, c_word = self._first_word_cache
        if c_lstart == lstart:
            return c_word
        _, _, content_start = self.line_indent(lstart)
        m = _FIRST_WORD_RE.match(self.text, content_start, min(self.n, content_start + 32))
        word = (
            m.group(0).lower()
            if m is not None and (m.end() >= self.n or self.text[m.end()] != ".")
            else ""
        )
        self._first_word_cache = (lstart, word)
        return word

    def is_line_key_value_or_header(self, lstart: int, match_start: int) -> bool:
        """Return True if ``text[lstart:match_start]`` looks like ``key:``, ``key=``, or ``Bearer``."""
        c_lstart, c_content_start, c_kv_end = self._kv_header_cache
        if c_lstart != lstart:
            _, _, c_content_start = self.line_indent(lstart)
            le = self.line_end_at(lstart)
            head = self.text[c_content_start : min(le, c_content_start + 14)].lower()
            if head.startswith("authorization:"):
                c_kv_end = c_content_start + 14
            elif head.startswith("bearer"):
                c_kv_end = c_content_start + 6
            else:
                kv_m = _INLINE_KEY_VAL_AT_RE.match(self.text, c_content_start, le)
                c_kv_end = kv_m.end() if kv_m is not None else -1
            self._kv_header_cache = (lstart, c_content_start, c_kv_end)
        if match_start <= c_content_start:
            return True
        return 0 <= c_kv_end <= match_start

    def skip_blank_lines(self, pos: int) -> int:
        r_start, r_end = self._blank_run
        if r_start <= pos < r_end:
            return r_end
        cur = pos
        text = self.text
        n = self.n
        while cur < n:
            le = self.line_end_at(cur)
            if _strip_diff_and_ws(text[cur:le]):
                break
            cur = n if le >= n else le + 1
        if cur > pos:
            self._blank_run = (pos, cur)
        return cur

    def skip_blank_and_comment_lines(self, pos: int) -> int:
        r_start, r_end = self._comment_run
        if r_start <= pos < r_end:
            return r_end
        cur = pos
        text = self.text
        n = self.n
        while cur < n:
            le = self.line_end_at(cur)
            stripped = _strip_diff_and_ws(text[cur:le])
            if not stripped or stripped.startswith(("#", "//")):
                cur = n if le >= n else le + 1
                continue
            break
        if cur > pos:
            self._comment_run = (pos, cur)
        return cur

    def find_closing_quote(self, quote: str, line_end: int, *, limit: int | None = None) -> int:
        """Find closing ``quote`` on a later line in strictly O(N) amortized time."""
        n = self.n if limit is None else min(self.n, limit)
        if line_end >= n:
            return -1
        pos = line_end + 1 if self.text[line_end] == "\n" else line_end
        if len(quote) == 3:
            while pos < n:
                qpos = self.next_delim(quote, pos)
                if qpos >= n:
                    return -1
                bs = 0
                k = qpos - 1
                while k >= pos and self.text[k] == "\\":
                    bs += 1
                    k -= 1
                if bs % 2 == 0:
                    return qpos
                pos = qpos + 1
            return -1

        qpos = self.next_delim(quote, pos)
        if qpos >= n:
            return -1
        if self.text.count("\n", pos, qpos) > _MAX_SINGLE_QUOTE_SPAN_LINES:
            return -1
        q_lstart = self.text.rfind("\n", pos, qpos)
        q_lstart = pos if q_lstart < 0 else q_lstart + 1
        q_lend = min(self.line_end_at(qpos), n)
        line = self.text[q_lstart:q_lend]
        q_count, first_rel = _count_unescaped_quote(line, quote)
        if q_count % 2 == 0 or first_rel < 0:
            return -1
        if q_count == 1:
            before = line[:first_rel]
            after = line[first_rel + 1 :].strip()
            if after and _UNCLOSED_ASSIGN_LINE_RE.search(line[: first_rel + 1]) is not None:
                return -1
            if before.rstrip().endswith(("=", ":", "(")) and after and after[0] not in ",)]};#":
                return -1
        return q_lstart + first_rel

    def extend_quoted_concat(
        self,
        after_close: int,
        quote: str,
        *,
        keep_closing_quote: bool,
        limit: int | None = None,
    ) -> int:
        """Extend past backslash/implicit/explicit multiline quoted string continuations."""
        text = self.text
        n = self.n if limit is None else min(self.n, limit)
        cur = after_close - len(quote) if keep_closing_quote else after_close
        pos = after_close

        while pos < n:
            p = pos
            saw_explicit_join = False
            saw_backslash = False
            saw_newline = False

            while p < n and text[p] in " \t":
                p += 1
            if p < n and text[p] in "+.":
                saw_explicit_join = True
                p += 1
                while p < n and text[p] in " \t":
                    p += 1
            if p < n and text[p] == "\\":
                b = p + 1
                while b < n and text[b] in " \t":
                    b += 1
                if b < n and text[b] == "\r":
                    b += 1
                if b < n and text[b] == "\n":
                    saw_backslash = True
                    saw_explicit_join = True
                    saw_newline = True
                    p = b + 1
            elif p < n and (text[p] == "#" or text.startswith("//", p)):
                le = min(self.line_end_at(p), n)
                if le < n and text[le] == "\n":
                    saw_newline = True
                    p = le + 1
            elif p < n and text[p] == "\r" and p + 1 < n and text[p + 1] == "\n":
                saw_newline = True
                p += 2
            elif p < n and text[p] == "\n":
                saw_newline = True
                p += 1

            if saw_newline:
                p = min(self.skip_blank_and_comment_lines(p), n)
                if p >= n:
                    break
                if text[p] in "+-" and not text.startswith(("+++", "---"), p):
                    p += 1
                while p < n and text[p] in " \t":
                    p += 1
                if p < n and text[p] in "+.":
                    saw_explicit_join = True
                    p += 1
                    while p < n and text[p] in " \t":
                        p += 1
                    if p < n and text[p] == "\\":
                        b = p + 1
                        while b < n and text[b] in " \t":
                            b += 1
                        if b < n and text[b] == "\r":
                            b += 1
                        if b < n and text[b] == "\n":
                            saw_backslash = True
                            p = min(self.skip_blank_and_comment_lines(b + 1), n)
                            if p < n and text[p] in "+-" and not text.startswith(("+++", "---"), p):
                                p += 1
                            while p < n and text[p] in " \t":
                                p += 1

            if p >= n:
                break

            str_p = p
            pref_m = _STR_PREFIX_RE.match(text, str_p)
            if pref_m is not None:
                str_p = pref_m.end()

            if str_p < n and text[str_p] in ('"', "'", "`"):
                qch = text[str_p]
                next_q = qch * 3 if qch in ('"', "'") and text.startswith(qch * 3, str_p) else qch
                val_start = str_p + len(next_q)
                le = min(self.line_end_at(val_start), n)
                close_pos = _find_same_line_close(text, val_start, le, next_q)
                if close_pos < 0:
                    close_pos = self.find_closing_quote(next_q, le, limit=n)
                if close_pos >= 0:
                    after_next = close_pos + len(next_q)
                    if not saw_explicit_join:
                        k = after_next
                        while k < n and text[k] in " \t":
                            k += 1
                        if k < n and text[k] == ":":
                            break
                    cur = close_pos if keep_closing_quote else after_next
                    pos = after_next
                    quote = next_q
                    continue
                end_line = le - 1 if le > val_start and text[le - 1] == "\r" else le
                cur = end_line
                pos = end_line
                break

            if saw_backslash and p < n and text[p] not in "\r\n,);]}":
                le = min(self.line_end_at(p), n)
                tok_end = p
                while tok_end < le and text[tok_end] not in " \t\r\n,;&)]}":
                    tok_end += 1
                if tok_end > p:
                    cur = tok_end
                    pos = tok_end
                    if text[tok_end - 1] == "\\":
                        pos = tok_end - 1
                        continue
                    break
            break

        return cur

    def extend_unquoted_continuations(
        self,
        match_end: int,
        base_diff: str,
        base_indent: int,
        *,
        allow_indented: bool,
        allow_dense_tail: bool = False,
    ) -> int:
        """Extend past backslash continuations and (optionally) indented/folded lines."""
        text = self.text
        n = self.n
        cur = match_end

        while cur < n:
            bs_pos = -1
            if cur > 0 and text[cur - 1] == "\\":
                bs_pos = cur - 1
            else:
                p = cur
                while p < n and text[p] in " \t":
                    p += 1
                if p < n and text[p] == "\\":
                    bs_pos = p
            if bs_pos < 0:
                break
            b = bs_pos + 1
            while b < n and text[b] in " \t":
                b += 1
            if b < n and text[b] == "\r":
                b += 1
            if b >= n or text[b] != "\n":
                break
            nxt = b + 1
            if nxt >= n:
                break
            if text[nxt] in "+-" and not text.startswith(("+++", "---"), nxt):
                nxt += 1
            while nxt < n and text[nxt] in " \t":
                nxt += 1
            if nxt >= n or text[nxt] in "\r\n":
                break
            str_p = nxt
            pref_m = _STR_PREFIX_RE.match(text, str_p)
            if pref_m is not None:
                str_p = pref_m.end()
            if str_p < n and text[str_p] in ('"', "'", "`"):
                qch = text[str_p]
                q = qch * 3 if qch in ('"', "'") and text.startswith(qch * 3, str_p) else qch
                val_start = str_p + len(q)
                le = self.line_end_at(val_start)
                close_pos = _find_same_line_close(text, val_start, le, q)
                if close_pos < 0:
                    close_pos = self.find_closing_quote(q, le)
                if close_pos >= 0:
                    cur = self.extend_quoted_concat(close_pos + len(q), q, keep_closing_quote=False)
                    break
                cur = le - 1 if le > val_start and text[le - 1] == "\r" else le
                break
            le = self.line_end_at(nxt)
            tok_end = nxt
            while tok_end < le and text[tok_end] not in " \t\r\n,;&)]}":
                tok_end += 1
            if tok_end == nxt:
                break
            cur = tok_end

        if allow_indented:
            le = self.line_end_at(cur)
            if le < n:
                t = cur
                while t < le and text[t] in " \t\r":
                    t += 1
                if t == le:
                    while le < n:
                        nxt = self.skip_blank_lines(le + 1)
                        if nxt >= n:
                            break
                        c_diff, c_indent, c_start = self.line_indent(nxt)
                        if c_indent <= base_indent:
                            break
                        if base_diff and c_diff and c_diff != base_diff:
                            break
                        c_le = self.line_end_at(nxt)
                        content = text[c_start:c_le].rstrip("\r").strip()
                        if not content or content.startswith(("#", "//", "}", "]", ")")):
                            break
                        if _INLINE_KEY_VAL_RE.match(content) is not None:
                            break
                        first_word = content.split(None, 1)[0].rstrip(":(").lower()
                        if first_word in _CODE_KEYWORDS:
                            break
                        cur = c_le - 1 if c_le > c_start and text[c_le - 1] == "\r" else c_le
                        le = c_le

        if allow_dense_tail:
            le = self.line_end_at(cur)
            while le < n:
                nxt = le + 1
                if nxt >= n:
                    break
                c_le = self.line_end_at(nxt)
                content = _strip_diff_and_ws(text[nxt:c_le])
                if not content or content.lower() in _CODE_KEYWORDS:
                    break
                if _DENSE_SECRET_TAIL_RE.match(content) is None:
                    break
                cur = c_le - 1 if c_le > nxt and text[c_le - 1] == "\r" else c_le
                le = c_le

        return cur


# ------------------------------------------------------------------ Provider & auth tokens

_BEARER_RULE: Final[tuple[re.Pattern[str], str]] = (
    re.compile(
        r"""(?i)(?<![A-Za-z0-9])Bearer(?:\s|\\\r?\n)+"""
        r"""(?:"(?!\[REDACTED)[A-Za-z0-9._~+/=-]{8,}"|'(?!\[REDACTED)[A-Za-z0-9._~+/=-]{8,}'"""
        r"""|(?!\[REDACTED)[A-Za-z0-9._~+/=-]{8,})"""
    ),
    "[REDACTED:bearer_token]",
)

_AUTH_SCHEME_RE: Final[re.Pattern[str]] = re.compile(
    r"""(?i)(?<![A-Za-z0-9_-])(Authorization["']?[ \t]*:[ \t]*)(?:(?:\r?\n[ \t]+)?(?:Basic|Token|ApiKey|Api-Key|Digest|OAuth|AWS4-HMAC-SHA256|Negotiate|NTLM)|\r?\n[ \t]+Bearer)[ \t]+"""
    r"""(?:"(?!\[REDACTED)[^"\r\n]{4,}"|'(?!\[REDACTED)[^'\r\n]{4,}'|(?!\[REDACTED)[^\s"',;&]{4,})"""
)

# Literal prefixes are assembled by concatenation so scripts/arch_lint.py never
# sees a secret-shaped literal in source.
_PROVIDER_RULES: Final[tuple[tuple[tuple[str, ...], re.Pattern[str], str], ...]] = (
    (
        ("sk" + "-",),
        re.compile(
            r"(?<![A-Za-z0-9])"
            + r"sk"
            + r"-(?:ant-[A-Za-z0-9_-]{8,}|(?:proj-|live-|test-)?[A-Za-z0-9_-]{10,})"
        ),
        "[REDACTED:api_key]",
    ),
    (
        ("sk" + "_live_", "rk" + "_live_"),
        re.compile(r"(?<![A-Za-z0-9])(?:sk|rk)" + r"_live_[A-Za-z0-9]{16,}"),
        "[REDACTED:api_key]",
    ),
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
        ("xox", "xapp-", "hooks.slack.com/services/"),
        re.compile(
            r"(?<![A-Za-z0-9])(?:"
            + r"xox"
            + r"[baprs]-[A-Za-z0-9-]+|"
            + r"xox"
            + r"e-(?:[0-9]-)?[A-Za-z0-9._-]*[A-Za-z0-9_-]|"
            + r"xapp-\d-[A-Za-z0-9-]+|"
            + r"hooks\.slack\.com/services/T[A-Z0-9]{6,}/B[A-Z0-9]{6,}/[A-Za-z0-9]{16,})"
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
        ("AI" + "za",),
        re.compile(r"(?<![A-Za-z0-9])" + r"AI" + r"za[0-9A-Za-z_-]{16,}"),
        "[REDACTED:google_api_key]",
    ),
    (
        ("AK" + "IA", "AS" + "IA"),
        re.compile(r"(?<![A-Z0-9])(?:" + r"AK" + r"IA|" + r"AS" + r"IA)[0-9A-Z]{16}(?![A-Z0-9])"),
        "[REDACTED:aws_access_key]",
    ),
    (
        ("hf_",),
        re.compile(r"(?<![A-Za-z0-9])hf_[A-Za-z0-9]{16,}"),
        "[REDACTED:api_key]",
    ),
    (
        ("npm_",),
        re.compile(r"(?<![A-Za-z0-9])npm_[A-Za-z0-9]{16,}"),
        "[REDACTED:api_key]",
    ),
    (
        ("pypi-",),
        re.compile(r"(?<![A-Za-z0-9])pypi-[A-Za-z0-9_-]{16,}"),
        "[REDACTED:api_key]",
    ),
    (
        ("SG.",),
        re.compile(r"(?<![A-Za-z0-9])SG\.[A-Za-z0-9_-]{16,}\.[A-Za-z0-9_-]{16,}"),
        "[REDACTED:api_key]",
    ),
)


def _apply_pattern_with_multiline(
    text: str,
    pattern: re.Pattern[str],
    replacement: str,
    *,
    keep_group1: bool = False,
) -> tuple[str, int]:
    """Replace ``pattern`` matches and consume any multiline continuations in O(N)."""
    state = _ScanState(text)
    parts: list[str] = []
    out_pos = 0
    pos = 0
    count = 0
    n = len(text)
    while pos < n:
        m = pattern.search(text, pos)
        if m is None:
            break
        m_start = m.end(1) if keep_group1 else m.start()
        m_end = m.end()
        lstart = state.line_start_at(m.start())
        base_diff, base_indent, _ = state.line_indent(lstart)

        matched_text = text[m_start:m_end]
        if (
            len(matched_text) >= 2
            and matched_text[-1] in ('"', "'")
            and matched_text[-1] in matched_text[:-1]
        ):
            quote_delim: str | None = matched_text[-1]
            ext_end = state.extend_quoted_concat(m_end, quote_delim, keep_closing_quote=False)
        else:
            scan_from = max(lstart, out_pos)
            quote_delim = _open_quote_before(text, scan_from, m_start)
            if quote_delim is not None:
                qlen = len(quote_delim)
                if text.startswith(quote_delim, m_end):
                    ext_end = state.extend_quoted_concat(
                        m_end + qlen, quote_delim, keep_closing_quote=True
                    )
                else:
                    le = state.line_end_at(m_end)
                    close_same = _find_same_line_close(text, m_end, le, quote_delim)
                    if close_same >= 0:
                        ext_end = m_end
                        concat_end = state.extend_quoted_concat(
                            close_same + qlen, quote_delim, keep_closing_quote=True
                        )
                        if concat_end > close_same:
                            ext_end = concat_end
                    else:
                        close_later = state.find_closing_quote(quote_delim, le)
                        if close_later >= 0:
                            ext_end = state.extend_quoted_concat(
                                close_later + qlen, quote_delim, keep_closing_quote=True
                            )
                        else:
                            end_line = le - 1 if le > m_end and text[le - 1] == "\r" else le
                            ext_end = state.extend_unquoted_continuations(
                                end_line,
                                base_diff,
                                base_indent,
                                allow_indented=True,
                                allow_dense_tail=True,
                            )
            else:
                allow_indented = state.is_line_key_value_or_header(lstart, m.start())
                ext_end = state.extend_unquoted_continuations(
                    m_end,
                    base_diff,
                    base_indent,
                    allow_indented=allow_indented,
                )

        parts.append(text[out_pos:m_start])
        parts.append(replacement)
        out_pos = ext_end
        pos = ext_end
        count += 1
    if count == 0:
        return text, 0
    parts.append(text[out_pos:])
    return "".join(parts), count


_PROVIDER_FAST_PRECHECK_RE: Final[re.Pattern[str]] = re.compile(
    r"(?i:authorization|bearer)"
    + r"|sk"
    + r"-(?:ant-|proj-|live-|test-|[A-Za-z0-9_-]{10})"
    + r"|(?:sk|rk)"
    + r"_live_"
    + r"|gh"
    + r"[pousr]_"
    + r"|github"
    + r"_pat_"
    + r"|xox"
    + r"[baprse]-"
    + r"|xapp-"
    + r"|hooks\.slack\.com/services/"
    + r"|eyJ"
    + r"|AI"
    + r"za"
    + r"|A[KS]"
    + r"IA"
    + r"|hf_|npm_|pypi-|SG\."
)


def scrub_provider_and_auth_tokens(text: str) -> tuple[str, int]:
    """Redact Bearer tokens, Authorization headers, and provider keys (with multiline tails)."""
    if _PROVIDER_FAST_PRECHECK_RE.search(text) is None:
        return text, 0
    current = text
    total = 0
    lowered: str | None = None

    if "authorization" in (lowered := current.lower()):
        current, count = _apply_pattern_with_multiline(
            current, _AUTH_SCHEME_RE, CREDENTIAL_TAG, keep_group1=True
        )
        if count:
            total += count
            lowered = None

    if lowered is None:
        lowered = current.lower()
    if "bearer" in lowered:
        current, count = _apply_pattern_with_multiline(current, _BEARER_RULE[0], _BEARER_RULE[1])
        if count:
            total += count

    for triggers, pattern, replacement in _PROVIDER_RULES:
        if not any(t in current for t in triggers):
            continue
        current, count = _apply_pattern_with_multiline(current, pattern, replacement)
        total += count

    return current, total


def scrub_extra_secrets(
    text: str,
    secrets: Sequence[str],
    replacement: str = "[REDACTED:donor_secret]",
) -> tuple[str, int]:
    """Redact caller-supplied secret prefixes plus any multiline continuations in O(N)."""
    if not secrets:
        return text, 0
    current = text
    total = 0
    for secret in secrets:
        if secret not in current:
            continue
        pattern = re.compile(re.escape(secret) + r"[A-Za-z0-9._~+/=-]*")
        current, count = _apply_pattern_with_multiline(current, pattern, replacement)
        total += count
    return current, total


# ------------------------------------------------------------------ Credential assignments

_NON_CREDENTIAL_SUFFIXES: Final[frozenset[str]] = frozenset(
    {
        "budget",
        "cap",
        "check",
        "cost",
        "count",
        "counts",
        "dir",
        "embed",
        "embedding",
        "enabled",
        "err",
        "error",
        "exists",
        "expires",
        "expiry",
        "file",
        "flag",
        "format",
        "gap",
        "header",
        "headers",
        "id",
        "ids",
        "idx",
        "index",
        "kind",
        "len",
        "length",
        "limit",
        "list",
        "logit",
        "logits",
        "map",
        "mask",
        "max",
        "metrics",
        "min",
        "mode",
        "name",
        "names",
        "ok",
        "path",
        "pool",
        "pos",
        "prefix",
        "present",
        "prob",
        "probs",
        "rate",
        "required",
        "set",
        "size",
        "slot",
        "span",
        "spent",
        "stats",
        "suffix",
        "table",
        "timeout",
        "total",
        "ttl",
        "type",
        "usage",
        "used",
        "valid",
        "window",
    }
)

_STRONG_CRED_STEMS: Final[frozenset[str]] = frozenset(
    {
        "access_key",
        "accesskey",
        "access_token",
        "accesstoken",
        "api_key",
        "apikey",
        "api_secret",
        "apisecret",
        "api_token",
        "apitoken",
        "app_secret",
        "auth_token",
        "authtoken",
        "bearer_token",
        "board_seed",
        "bot_token",
        "client_secret",
        "clientsecret",
        "control_token",
        "db_password",
        "db_secret",
        "encryption_key",
        "github_token",
        "jwt_secret",
        "oauth_token",
        "passphrase",
        "passwd",
        "password",
        "private_key",
        "privatekey",
        "pwd",
        "refresh_token",
        "refreshtoken",
        "secret",
        "secret_key",
        "secretkey",
        "session_token",
        "signing_key",
        "signing_secret",
        "slack_token",
        "webhook_secret",
        "worker_token",
    }
)

_STRONG_SUFFIX_WORDS: Final[tuple[str, ...]] = (
    "password",
    "passwd",
    "passphrase",
    "pwd",
    "secret",
    "apikey",
    "api_key",
    "access_key",
    "secret_key",
    "private_key",
    "signing_key",
    "encryption_key",
    "auth_token",
    "access_token",
    "refresh_token",
    "api_token",
    "bearer_token",
    "session_token",
    "oauth_token",
    "bot_token",
    "worker_token",
    "control_token",
    "github_token",
    "slack_token",
    "board_seed",
)

_CAMEL_1_RE: Final[re.Pattern[str]] = re.compile(r"([a-z0-9])([A-Z])")
_CAMEL_2_RE: Final[re.Pattern[str]] = re.compile(r"([A-Z]+)([A-Z][a-z])")

_ASSIGN_HEADER_RE: Final[re.Pattern[str]] = re.compile(
    r"""(?m)(?<![A-Za-z0-9_$-])((["']?)([A-Za-z_][A-Za-z0-9_-]{1,63})\2[ \t]*(:=|(?<!:):(?!=|:)|=(?!=))[ \t]*)"""
)
_PRECEDING_KEYWORD_RE: Final[re.Pattern[str]] = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)[ \t]*\Z")
_YAML_BLOCK_SCALAR_HEAD_RE: Final[re.Pattern[str]] = re.compile(r"[|>][+-]?[1-9]?[+-]?[ \t]*")
_BENIGN_PWD_PREFIXES: Final[frozenset[str]] = frozenset(
    {"cur", "curr", "old", "orig", "prev", "saved", "work", "working"}
)
_SHELL_PATH_RE: Final[re.Pattern[str]] = re.compile(
    r"^(?:/|\.{1,2}/|~/)[A-Za-z0-9._@~+-]+(?:/[A-Za-z0-9._@~+-]*)*$"
)
_MULTI_SEG_PATH_RE: Final[re.Pattern[str]] = re.compile(
    r"^(?:/|\.{1,2}/|~/)[A-Za-z0-9._@~+-]+(?:/[A-Za-z0-9._@~+-]+)+/?$"
)
_TYPE_OR_LITERAL_NON_SECRETS: Final[frozenset[str]] = frozenset(
    {
        "any",
        "bool",
        "boolean",
        "bytes",
        "dict",
        "empty",
        "eof",
        "error",
        "false",
        "float",
        "int",
        "integer",
        "invalid",
        "list",
        "mapping",
        "nil",
        "none",
        "null",
        "number",
        "object",
        "optional",
        "password",
        "secret",
        "sequence",
        "set",
        "str",
        "string",
        "token",
        "true",
        "tuple",
        "undefined",
        "union",
        "unknown",
        "usize",
        "i32",
        "i64",
        "u32",
        "u64",
        "f32",
        "f64",
        "vec",
    }
)
_CODE_EXPR_PREFIXES: Final[tuple[str, ...]] = (
    "self.",
    "this.",
    "os.",
    "env.",
    "process.",
    "req.",
    "request.",
    "config.",
    "settings.",
    "args.",
    "kwargs.",
    "ctx.",
    "params.",
    "state.",
    "secrets.",
)
_ENV_DEFAULT_RE: Final[re.Pattern[str]] = re.compile(
    r"""(?<![A-Za-z0-9_])(?:os\.getenv|os\.environ\.get|getenv)[ \t]*\([ \t]*["']([A-Za-z_][A-Za-z0-9_-]{1,63})["'][ \t]*,[ \t]*"""
    r"""(?:default[ \t]*=[ \t]*)?(?:rb|br|rf|fr|[rbuft])?(["'])""",
    re.IGNORECASE,
)


_KNOWN_TYPE_NAMES: Final[frozenset[str]] = frozenset(
    {
        "any",
        "annotated",
        "arc",
        "bool",
        "boolean",
        "box",
        "bytes",
        "char",
        "classvar",
        "dict",
        "double",
        "f32",
        "f64",
        "final",
        "float",
        "i8",
        "i16",
        "i32",
        "i64",
        "i128",
        "int",
        "integer",
        "isize",
        "list",
        "mapping",
        "never",
        "nil",
        "none",
        "null",
        "number",
        "object",
        "option",
        "optional",
        "result",
        "secretstr",
        "sequence",
        "set",
        "str",
        "string",
        "tuple",
        "u8",
        "u16",
        "u32",
        "u64",
        "u128",
        "undefined",
        "union",
        "unknown",
        "usize",
        "vec",
        "void",
    }
)
_TYPE_IDENT_PATH_RE: Final[re.Pattern[str]] = re.compile(
    r"[A-Za-z_][A-Za-z0-9_]*(?:(?:\.|::)[A-Za-z_][A-Za-z0-9_]*)*"
)
_RUST_LIFETIME_RE: Final[re.Pattern[str]] = re.compile(r"'[a-z_][a-z0-9_]*")
_INLINE_KV_SPLIT_RE: Final[re.Pattern[str]] = re.compile(
    r"""^[ \t]*(["']?)([A-Za-z_][A-Za-z0-9_.-]{0,63})\1([ \t]*)(:(?!=|:)|=(?!=)|:=)"""
)
_SHELL_VAR_RE: Final[re.Pattern[str]] = re.compile(r"^\$[A-Za-z_][A-Za-z0-9_]*$")
_SHELL_BRACE_NAME_RE: Final[re.Pattern[str]] = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)")
_SHELL_BRACE_FULL_RE: Final[re.Pattern[str]] = re.compile(r"^\$\{([A-Za-z_][A-Za-z0-9_]*)\}$")
_SHELL_PARAM_OP_RE: Final[re.Pattern[str]] = re.compile(r"^(?::[-=+?]|[-=+?])")
_WIN_ENV_RE: Final[re.Pattern[str]] = re.compile(r"^%[A-Z_][A-Z0-9_]*%$")
_PCT_FMT_FLAGS: Final[str] = "-+#0 "
_PCT_FMT_CONVS: Final[str] = "diouxXeEfFgGcrsavq%"
_TRAILING_DELIM_PUNCT: Final[str] = ",;:"
_CLOSER_OR_PUNCT: Final[str] = ")]},;:"
_OUTER_QUOTE_AFTER: Final[str] = " \t\r\n,;&)]}:.[%+/|><\\"
_ALNUM_RE: Final[re.Pattern[str]] = re.compile(r"[^\W_]")
_JSON_AFTER_CLOSE_Q: Final[str] = ",}]:"
_JSON_BEFORE_OPEN_Q: Final[str] = "{[:,"
_INTER_STRING_SEP_RE: Final[re.Pattern[str]] = re.compile(
    r"^[ \t\r\n,{}\[\]:0-9.eE+-]*(?:(?:true|false|null|True|False|None)[ \t\r\n,{}\[\]:0-9.eE+-]*)*$"
)
_BRACKET_SCAN_RE: Final[re.Pattern[str]] = re.compile(r"""[\\"'()\[\]{}>]""")
_BRACKET_QUOTE_SCAN_RE: Final[re.Pattern[str]] = re.compile(r"""["'\\]""")
_NEAR_BRACKET_SPAN: Final[int] = 256
_MAX_NESTED_INTERPOLATION: Final[int] = 16
_SHELL_QUOTE_OPEN_PREV: Final[str] = " \t-=+?:([{,|;&<>/#%@^!~\"'`"
_PY_QUOTE_OPEN_PREV: Final[str] = "([{,=+-*/%|&<>:!~^@\"'"
_PY_KEYWORD_TAIL_RE: Final[re.Pattern[str]] = re.compile(
    r"(?<![A-Za-z0-9_])(?:or|if|in|is|and|not|else|await|yield|lambda)$"
)
_CROSSING_CLOSE_PREV: Final[str] = " \t;,+&|<>="
_CROSSING_SHELL_OP_RE: Final[re.Pattern[str]] = re.compile(r"[ \t]*[;|&<>]")
_CROSSING_SHELL_ARG_RE: Final[re.Pattern[str]] = re.compile(r"[ \t]+(?:-|[A-Za-z_][A-Za-z0-9_]*=)")
_CROSSING_PY_CONCAT_RE: Final[re.Pattern[str]] = re.compile(r"[ \t]*\+[ \t]*[a-z_.]+[ \t]*\+[ \t]*")
_WORD6_RE: Final[re.Pattern[str]] = re.compile(r"[A-Za-z0-9_]{6,}")
_ECHO_CMD_RE: Final[re.Pattern[str]] = re.compile(r"[ \t]*(echo|printf)(?=[ \t])")
_SHELL_WORD_RE: Final[re.Pattern[str]] = re.compile(
    r"""(?:"(?:\\.|[^"\\])*"|'[^']*'|\\.|[^\s"'\\|;&<>()])+"""
)
_ECHO_FLAG_RE: Final[re.Pattern[str]] = re.compile(r"-[neEv]+|--")
# Single-quoted runs and backslash escapes never expand; only ``exp`` does.
_SHELL_EXPANSION_RE: Final[re.Pattern[str]] = re.compile(
    r"""\\.|(?P<sq>'[^']*')|(?P<dq>"(?:\\.|[^"\\])*")|(?P<exp>\$[\w{(@*#?$!-]|`)"""
)
_DQ_EXPANSION_RE: Final[re.Pattern[str]] = re.compile(r"\\.|(?P<exp>\$[\w{(@*#?$!-]|`)")
_UNQUOTED_STOP_EQ_RE: Final[re.Pattern[str]] = re.compile(r"[ \t\r\n,;&]")
_UNQUOTED_STOP_COLON_RE: Final[re.Pattern[str]] = re.compile(r"[ \t\r\n,;]")
_QUOTE_SCAN_RE: Final[re.Pattern[str]] = re.compile(r'"""|\'\'\'|["\'#\n\\]')
_QUOTE_CLOSE_RE: Final[dict[str, re.Pattern[str]]] = {
    '"': re.compile(r'["\\\n]'),
    "'": re.compile(r"['\\\n]"),
    '"""': re.compile(r'"""|\\'),
    "'''": re.compile(r"'''|\\"),
}
_FSTRING_CLOSE_RE: Final[dict[str, re.Pattern[str]]] = {
    '"': re.compile(r'["\\\n{]'),
    "'": re.compile(r"['\\\n{]"),
}
_DQ_SHELL_CLOSE_RE: Final[re.Pattern[str]] = re.compile(r'["\\\n]|\$[{(]')
_LOOKUP_KEY_LITERAL_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z_][A-Za-z0-9_./:-]{0,63}$")
_KW_ARG_PREFIX_RE: Final[re.Pattern[str]] = re.compile(
    r"^([A-Za-z_][A-Za-z0-9_]*)[ \t]*=(?!=)[ \t]*"
)
_FALLBACK_KW_NAMES: Final[frozenset[str]] = frozenset(
    {"default", "fallback", "value", "val", "secret", "password", "passwd", "pwd", "token"}
)
_QUOTED_LIT_SCAN_RE: Final[re.Pattern[str]] = re.compile(
    r"""(?<![A-Za-z0-9_])(?:rb|br|rf|fr|[rbuft])?("(?:\\.|[^"\\\r\n])*"|'(?:\\.|[^'\\\r\n])*'|`(?:\\.|[^`\\\r\n])*`)""",
    re.IGNORECASE,
)
_SIMPLE_REF_RE: Final[re.Pattern[str]] = re.compile(r"^&[a-z_][a-z0-9_.]*$")
_SIMPLE_DEREF_RE: Final[re.Pattern[str]] = re.compile(r"^\*[a-z_][a-z0-9_.]*$")
# No `^`: also matched at a non-zero offset, where `^` never matches.
_CODE_CALL_HEAD_RE: Final[re.Pattern[str]] = re.compile(
    r"[A-Za-z_][A-Za-z0-9_]*(?:(?:\.|::)[A-Za-z_][A-Za-z0-9_]*)*"
)
_TUPLE_LHS_TOK_RE: Final[re.Pattern[str]] = re.compile(
    r"^[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*$"
)
_TUPLE_UNPACK_REST_RE: Final[re.Pattern[str]] = re.compile(
    r"^[A-Za-z_][A-Za-z0-9_.]*(?:[ \t]*,[ \t]*[A-Za-z_][A-Za-z0-9_.]*)*[ \t]+=(?!=)"
)
_CLOSER_TO_OPENER: Final[dict[str, str]] = {")": "(", "]": "[", "}": "{"}
_OPENER_TO_CLOSER: Final[dict[str, str]] = {"(": ")", "[": "]", "{": "}", "<": ">"}
_CODE_POSTFIX_STARTS: Final[str] = " \t\r\n,;)]}.([|&?+-*/:=#"
_CODE_BINARY_OPS: Final[tuple[str, ...]] = (
    "!=",
    "<=",
    ">=",
    "+=",
    "-=",
    "*=",
    "/=",
    "%=",
    "&=",
    "|=",
    "^=",
    ":=",
)


def _skip_hws(seg: str, pos: int) -> int:
    n = len(seg)
    while pos < n and seg[pos] in " \t":
        pos += 1
    return pos


def _is_pct_format_spec(val: str) -> bool:
    """Deterministic O(len(val)) parser for printf / Python ``%`` format specifiers."""
    n = len(val)
    if n < 2 or val[0] != "%":
        return False
    i = 1
    if val[i] == "(":
        if i + 1 >= n or not (val[i + 1].isalpha() or val[i + 1] == "_"):
            return False
        j = i + 2
        while j < n and (val[j].isalnum() or val[j] == "_"):
            j += 1
        if j >= n or val[j] != ")":
            return False
        i = j + 1
    elif val[i].isdigit():
        j = i + 1
        while j < n and val[j].isdigit():
            j += 1
        if j < n and val[j] == "$":
            i = j + 1
    while i < n and val[i] in _PCT_FMT_FLAGS:
        i += 1
    if i < n and val[i] == "*":
        i += 1
    else:
        while i < n and val[i].isdigit():
            i += 1
    if i < n and val[i] == ".":
        i += 1
        if i < n and val[i] == "*":
            i += 1
        else:
            while i < n and val[i].isdigit():
                i += 1
    if i < n and val[i] in "hlL":
        i += 1
    return i == n - 1 and val[i] in _PCT_FMT_CONVS


def _is_plausible_type_name(ident_path: str, *, allow_single_upper: bool = False) -> bool:
    parts = re.split(r"::|\.", ident_path)
    leaf = parts[-1]
    if _looks_like_secret_lhs(leaf):
        return False
    is_known = leaf.lower() in _KNOWN_TYPE_NAMES
    is_pascal = (
        len(leaf) >= 2
        and leaf[0].isupper()
        and leaf.replace("_", "").isalpha()
        and any(c.islower() for c in leaf)
    )
    is_type_param = allow_single_upper and len(leaf) == 1 and leaf.isupper()
    if not (is_known or is_pascal or is_type_param):
        return False
    if len(parts) == 1:
        return True
    return all(
        part.replace("_", "").isalpha() and not _looks_like_secret_lhs(part) for part in parts[:-1]
    )


def _parse_type_atom(seg: str, pos: int, depth: int) -> tuple[int, bool]:
    """Parse one type atom from ``seg[pos:]``; return ``(end, saw_syntax)`` or ``(-1, False)``."""
    n = len(seg)
    p = pos
    saw_syntax = False
    if p >= n:
        return -1, False

    if seg[p] == "&":
        saw_syntax = True
        p = _skip_hws(seg, p + 1)
        lt_m = _RUST_LIFETIME_RE.match(seg, p)
        if lt_m is not None:
            p = _skip_hws(seg, lt_m.end())
        if seg.startswith("mut", p) and p + 3 < n and seg[p + 3] in " \t":
            p = _skip_hws(seg, p + 3)
    elif seg.startswith("mut", p) and p + 3 < n and seg[p + 3] in " \t":
        saw_syntax = True
        p = _skip_hws(seg, p + 3)

    ident_m = _TYPE_IDENT_PATH_RE.match(seg, p)
    if ident_m is None:
        return -1, False
    ident_path = ident_m.group(0)
    if not _is_plausible_type_name(ident_path, allow_single_upper=depth > 0):
        return -1, False
    p = ident_m.end()
    if "::" in ident_path:
        saw_syntax = True

    if p < n and seg[p] in ("[", "<"):
        if seg.startswith("[]", p):
            saw_syntax = True
            p += 2
        elif depth < 4:
            close_ch = "]" if seg[p] == "[" else ">"
            p = _skip_hws(seg, p + 1)
            arg_count = 0
            while p < n and seg[p] != close_ch:
                if arg_count > 0:
                    if seg[p] != ",":
                        return -1, False
                    p = _skip_hws(seg, p + 1)
                if close_ch == "]" and seg.startswith("...", p):
                    p = _skip_hws(seg, p + 3)
                else:
                    lt_m = _RUST_LIFETIME_RE.match(seg, p)
                    if lt_m is not None:
                        p = _skip_hws(seg, lt_m.end())
                    else:
                        sub_end, _ = _parse_type_expr(seg, p, depth + 1)
                        if sub_end < 0:
                            return -1, False
                        p = _skip_hws(seg, sub_end)
                arg_count += 1
            if p >= n or seg[p] != close_ch or arg_count == 0:
                return -1, False
            p += 1
            saw_syntax = True
        else:
            return -1, False

    while p < n:
        if seg[p] == "?":
            saw_syntax = True
            p += 1
        elif seg.startswith("[]", p):
            saw_syntax = True
            p += 2
        else:
            break

    return p, saw_syntax


def _parse_type_expr(seg: str, pos: int, depth: int) -> tuple[int, bool]:
    """Parse a Python/TS/Rust type expression (unions/generics, never unbracketed commas)."""
    p, saw_syntax = _parse_type_atom(seg, pos, depth)
    if p < 0:
        return -1, False
    n = len(seg)
    while True:
        p2 = _skip_hws(seg, p)
        if p2 < n and seg[p2] in ("|", "&") and not seg.startswith(("||", "&&"), p2):
            p3 = _skip_hws(seg, p2 + 1)
            nxt_end, _ = _parse_type_atom(seg, p3, depth)
            if nxt_end < 0:
                return -1, False
            saw_syntax = True
            p = nxt_end
            continue
        break
    return p, saw_syntax


def _match_typed_assign_eq(text: str, val_pos: int, line_end: int) -> int:
    """If ``text[val_pos:line_end]`` starts with ``<Type> = ...``, return offset after ``= ``."""
    seg = text[val_pos : min(line_end, val_pos + 128)]
    p, saw_syntax = _parse_type_expr(seg, 0, 0)
    if p <= 0:
        return -1
    p_eq = _skip_hws(seg, p)
    had_space = p_eq > p
    if p_eq >= len(seg) or seg[p_eq] != "=" or seg.startswith("==", p_eq):
        return -1
    after_eq = _skip_hws(seg, p_eq + 1)
    type_str = seg[:p]
    if not saw_syntax and type_str.lower() not in _KNOWN_TYPE_NAMES and not had_space:
        return -1
    if not had_space and (after_eq >= len(seg) or seg[after_eq] in "\r\n,;)]}"):
        return -1
    return val_pos + after_eq


def _looks_like_secret_lhs(lhs: str) -> bool:
    """Return True if ``lhs`` looks like a high-entropy secret rather than a config/code key."""
    if len(lhs) < 6:
        return False
    probe = lhs[:256]
    for seg in re.split(r"[_.-]+", probe):
        if len(seg) < 6:
            continue
        has_lower = False
        has_upper = False
        digit_count = 0
        digit_runs = 0
        in_digit = False
        transitions = 0
        prev_cls = -1
        for idx, ch in enumerate(seg):
            if "a" <= ch <= "z":
                cls = 0
                has_lower = True
                in_digit = False
            elif "A" <= ch <= "Z":
                cls = 1
                has_upper = True
                in_digit = False
            elif "0" <= ch <= "9":
                cls = 2
                digit_count += 1
                if not in_digit:
                    digit_runs += 1
                    in_digit = True
            else:
                cls = 3
                in_digit = False
            if prev_cls >= 0 and cls != prev_cls and not (idx == 1 and prev_cls == 1 and cls == 0):
                transitions += 1
            prev_cls = cls
        if digit_count >= 4:
            return True
        if digit_runs >= 2 and len(seg) >= 7:
            return True
        if has_lower and has_upper and digit_count >= 2:
            return True
        if has_lower and has_upper and digit_count >= 1 and transitions >= 4:
            return True
        if has_lower and has_upper and transitions >= 5:
            return True
    if "-" in probe and not probe.isupper():
        for seg in probe.split("-"):
            if len(seg) >= 4 and seg.isdigit():
                return True
    return False


def _is_inline_kv_header(raw: str) -> bool:
    """Return True if ``raw`` starts with a genuine config/code ``key: val`` or ``key=val``."""
    m = _INLINE_KV_SPLIT_RE.match(raw)
    if m is None:
        return False
    quote, lhs, ws_before, op = m.group(1), m.group(2), m.group(3), m.group(4)
    if quote or op == ":=":
        return True
    after_op = raw[m.end() :]
    if op == "=" and not ws_before and not after_op.strip():
        return lhs.isupper() or (
            len(lhs) <= 12 and lhs.islower() and lhs.replace("_", "").isalpha()
        )
    return not _looks_like_secret_lhs(lhs)


def _find_unescaped_quote(s: str, quote: str, pos: int, end: int) -> int:
    """Return the index of the next unescaped ``quote`` in ``s[pos:end]``, or ``-1``."""
    while pos < end:
        m = _BRACKET_QUOTE_SCAN_RE.search(s, pos, end)
        if m is None:
            return -1
        if m.group(0) == quote:
            return m.start()
        pos = m.start() + (2 if m.group(0) == "\\" else 1)
    return -1


def _is_python_quote_open_position(s: str, open_idx: int, quote_idx: int) -> bool:
    """Return True if a string literal may start at ``quote_idx`` inside ``s[open_idx]``'s expr."""
    k = quote_idx - 1
    while k > open_idx and s[k] in " \t":
        k -= 1
    if k <= open_idx or s[k] in _PY_QUOTE_OPEN_PREV:
        return True
    if not (s[k].isalnum() or s[k] == "_"):
        return False
    if k == quote_idx - 1 and _is_python_str_prefix(s, open_idx + 1, quote_idx):
        return True
    return _PY_KEYWORD_TAIL_RE.search(s, max(open_idx + 1, k - 7), k + 1) is not None


def _nested_quote_crosses_outer(s: str, open_q: int, close_q: int, *, mid_word: bool) -> bool:
    """Return True if ``s[open_q:close_q + 1]`` is code *between* two strings, not a nested one.

    An unclosed ``${``/``{`` makes the outer string's closing quote pair up with the
    next string's opening quote, e.g. ``" && echo "``. A quote at a valid expression
    start is presumed nested, and secret-shaped text is never left outside the span.
    """
    if s[close_q - 1] not in _CROSSING_CLOSE_PREV:
        return False
    nxt = s[close_q + 1]
    if not mid_word:
        return nxt == "}" and _CROSSING_PY_CONCAT_RE.fullmatch(s, open_q + 1, close_q) is not None
    if _CROSSING_SHELL_OP_RE.match(s, open_q + 1, close_q) is None and (
        nxt in ")]}" or _CROSSING_SHELL_ARG_RE.match(s, open_q + 1, close_q) is None
    ):
        return False
    words = _WORD6_RE.finditer(s, open_q + 1, min(len(s), close_q + 65))
    return not any(_looks_like_secret_lhs(w.group(0)) for w in words)


def _scan_matching_bracket(
    s: str,
    open_idx: int,
    end_limit: int,
    *,
    outer_q: str | None,
    allow_same_quote: bool,
) -> tuple[int, int]:
    """Return ``(close_idx, stop_idx)`` for ``s[open_idx]``.

    ``close_idx`` is ``-1`` on failure; ``stop_idx == end_limit`` then means the scan ran
    out of room, while a smaller value means the text is structurally unbalanced.
    """
    stack: list[str] = [_OPENER_TO_CLOSER[s[open_idx]]]
    i = open_idx + 1
    in_quote: str | None = None
    outer_single = outer_q if outer_q is not None and len(outer_q) == 1 else None
    outer_triple = outer_q if outer_q is not None and len(outer_q) == 3 else None
    is_shell = open_idx > 0 and s[open_idx - 1] == "$"
    is_dq_shell_param = is_shell and allow_same_quote and outer_single == '"' and s[open_idx] == "{"
    while i < end_limit:
        scan_re = _BRACKET_QUOTE_SCAN_RE if in_quote is not None else _BRACKET_SCAN_RE
        m = scan_re.search(s, i, end_limit)
        if m is None:
            return -1, end_limit
        i = m.start()
        ch = s[i]
        # Never cross an unescaped outer triple-quote closing delimiter.
        if outer_triple is not None and s.startswith(outer_triple, i):
            return -1, i
        if outer_single is not None and ch == outer_single:
            if not allow_same_quote:
                return -1, i
            if in_quote is not None:
                # Different quote open (e.g. `'` inside `"`): treat outer_single as literal char.
                i += 1
                continue
            mid_word = False
            if is_shell:
                mid_word = s[i - 1] not in _SHELL_QUOTE_OPEN_PREV
            elif not _is_python_quote_open_position(s, open_idx, i):
                return -1, i
            close_q = _find_unescaped_quote(s, ch, i + 1, end_limit)
            if close_q < 0 or close_q + 1 >= end_limit:
                return -1, end_limit
            if _nested_quote_crosses_outer(s, i, close_q, mid_word=mid_word):
                return -1, close_q
            i = close_q + 1
            continue
        if in_quote is not None:
            if len(in_quote) == 2:
                # Escaped inner quote pair (e.g. `\"...\"` inside JSON strings).
                qch = in_quote[1]
                if ch == "\\":
                    if i + 1 >= end_limit:
                        return -1, end_limit
                    nxt = s[i + 1]
                    if nxt == qch:
                        in_quote = None
                        i += 2
                        continue
                    if nxt == "\\":
                        if i + 3 < end_limit and s[i + 2] == "\\" and s[i + 3] in (qch, "\\"):
                            i += 4
                            continue
                        if i + 2 < end_limit and s[i + 2] != outer_single:
                            i += 3
                            continue
                    i += 2
                    continue
                i += 1
                continue
            if ch == "\\":
                if (
                    outer_single is not None
                    and not allow_same_quote
                    and i + 1 < end_limit
                    and s[i + 1] == "\\"
                ):
                    if i + 3 < end_limit and s[i + 2] == "\\" and s[i + 3] == "\\":
                        i += 4
                        continue
                    if i + 2 < end_limit and s[i + 2] == in_quote:
                        i += 3
                        continue
                i += 2
                continue
            if ch == in_quote:
                in_quote = None
            i += 1
            continue
        if ch == "\\" and i + 1 < end_limit:
            nxt = s[i + 1]
            if nxt == "\\":
                i += 2
                continue
            if nxt in ('"', "'"):
                in_quote = "\\" + nxt
                i += 2
                continue
        if ch in ('"', "'"):
            # Inside `"${VAR:-don't}"` a mid-word apostrophe is a literal character.
            if not (is_dq_shell_param and ch == "'" and s[i - 1].isalnum()):
                in_quote = ch
        elif ch in ("(", "[", "{"):
            stack.append(_OPENER_TO_CLOSER[ch])
        elif ch == stack[-1]:
            stack.pop()
            if not stack:
                return i, i
        elif ch in (")", "]", "}"):
            return -1, i
        i += 1
    return -1, end_limit


def _find_matching_bracket(
    s: str,
    open_idx: int,
    *,
    outer_q: str | None = None,
    allow_same_quote: bool = False,
) -> int:
    """Find matching closer for ``s[open_idx]`` within a bounded O(1) prefix, or ``-1``."""
    if open_idx >= len(s):
        return -1
    closer = _OPENER_TO_CLOSER.get(s[open_idx])
    if closer is None:
        return -1
    end_limit = min(len(s), open_idx + _NEAR_BRACKET_SPAN)
    if s.find(closer, open_idx + 1, end_limit) < 0:
        return -1
    return _scan_matching_bracket(
        s, open_idx, end_limit, outer_q=outer_q, allow_same_quote=allow_same_quote
    )[0]


class _BracketMatcher:
    """Line-bounded bracket matcher whose total long-range work is capped at O(N).

    Matches within ``_NEAR_BRACKET_SPAN`` chars are free. Longer scans draw on a per-line
    budget linear in the line length, so repeated unclosed openers cannot go quadratic
    and one pathological line cannot starve later lines.
    """

    __slots__ = ("_budget", "_line_end", "state")

    def __init__(self, text: str) -> None:
        self.state = _ScanState(text)
        self._line_end = -1
        self._budget = 0

    def has_budget(self, open_idx: int) -> bool:
        """Return True if long scans are still allowed on the line holding ``open_idx``."""
        line_end = self.state.line_end_at(open_idx)
        if line_end != self._line_end:
            self._line_end = line_end
            self._budget = max(4096, 8 * (line_end - open_idx))
        return self._budget > 0

    def find(
        self, open_idx: int, le: int, *, outer_q: str | None, allow_same_quote: bool
    ) -> tuple[int, bool]:
        """Return ``(close_idx, exhausted)``; ``exhausted`` means no budget was left to decide."""
        text = self.state.text
        if self.state.next_delim(_OPENER_TO_CLOSER[text[open_idx]], open_idx + 1) >= le:
            return -1, False
        near = min(le, open_idx + _NEAR_BRACKET_SPAN)
        close, stop = _scan_matching_bracket(
            text, open_idx, near, outer_q=outer_q, allow_same_quote=allow_same_quote
        )
        if close >= 0 or stop < near or near >= le:
            return close, False
        if not self.has_budget(open_idx):
            return -1, True
        close, stop = _scan_matching_bracket(
            text, open_idx, le, outer_q=outer_q, allow_same_quote=allow_same_quote
        )
        self._budget -= stop - open_idx
        return close, False


def _strip_unmatched_closers(s: str) -> str:
    """Trim trailing punctuation (``,;:``) interleaved with unmatched ``)``, ``]``, ``}`` in O(len(s))."""
    end = len(s)
    if end == 0 or (
        s[end - 1] not in _CLOSER_TO_OPENER and s[end - 1] not in _TRAILING_DELIM_PUNCT
    ):
        return s
    balance = {
        ")": s.count(")") - s.count("("),
        "]": s.count("]") - s.count("["),
        "}": s.count("}") - s.count("{"),
    }
    while end > 0:
        ch = s[end - 1]
        if ch in _TRAILING_DELIM_PUNCT:
            end -= 1
            continue
        if ch in balance and balance[ch] > 0:
            balance[ch] -= 1
            end -= 1
            continue
        break
    return s[:end]


def _is_python_str_prefix(text: str, lstart: int, quote_idx: int) -> bool:
    """Return True if ``text[:quote_idx]`` ends with a standalone Python string prefix."""
    p = quote_idx
    if p <= lstart:
        return False
    if text[p - 1].lower() in "rbuft":
        if p - 1 == lstart or not (text[p - 2].isalnum() or text[p - 2] == "_"):
            return True
        if (
            p - 2 >= lstart
            and text[p - 2 : p].lower() in ("rb", "br", "rf", "fr")
            and (p - 2 == lstart or not (text[p - 3].isalnum() or text[p - 3] == "_"))
        ):
            return True
    return False


def _is_python_fstring_prefix(text: str, lstart: int, quote_idx: int) -> bool:
    """Return True if ``text[:quote_idx]`` ends with a standalone Python f-string prefix."""
    p = quote_idx
    if p <= lstart:
        return False
    c1 = text[p - 1].lower()
    if c1 == "f":
        if p - 1 == lstart or not (text[p - 2].isalnum() or text[p - 2] == "_"):
            return True
        if (
            p - 2 >= lstart
            and text[p - 2].lower() == "r"
            and (p - 2 == lstart or not (text[p - 3].isalnum() or text[p - 3] == "_"))
        ):
            return True
    elif (
        c1 == "r"
        and p - 2 >= lstart
        and text[p - 2].lower() == "f"
        and (p - 2 == lstart or not (text[p - 3].isalnum() or text[p - 3] == "_"))
    ):
        return True
    return False


def _is_escaped_at(text: str, start: int, pos: int) -> bool:
    """Return True if ``text[pos]`` is preceded by an odd number of backslashes since ``start``."""
    bs = 0
    k = pos - 1
    while k >= start and text[k] == "\\":
        bs += 1
        k -= 1
    return (bs & 1) == 1


def _find_last_unescaped_tq(text: str, q3: str) -> int:
    """Return the index of the last unescaped ``q3`` in ``text``, or ``-1``."""
    pos = len(text)
    while pos >= 3:
        idx = text.rfind(q3, 0, pos)
        if idx < 0:
            return -1
        if not _is_escaped_at(text, 0, idx):
            return idx
        pos = idx
    return -1


def _advance_outer_quote(
    text: str,
    q_pos: int,
    q_open: str | None,
    target: int,
    *,
    cur_lstart: int,
    q_is_fstring: bool = False,
    last_tq: dict[str, int] | None = None,
    ignore_triple: bool = False,
    line_end: int | None = None,
    matcher: _BracketMatcher | None = None,
    depth: int = 0,
) -> tuple[int, str | None, bool, tuple[int, str, bool] | None]:
    """Monotonically advance quote state from ``q_pos`` to ``target`` in O(delta).

    Single quotes (``"`` / ``'``) reset at newlines; triple quotes (``\"\"\"`` /
    ``'''``) persist across newlines only when a matching closing triple quote
    exists ahead, so a stray unmatched ``\"\"\"`` never poisons later lines.
    Also tracks Python PEP 701 f-string prefixes and jumps over completed
    same-line ``{...}`` (f-string) and ``${...}``/``$(...)`` (double-quoted shell)
    interpolations containing nested quotes.
    """
    le = len(text) if line_end is None else line_end
    if matcher is None:
        matcher = _BracketMatcher(text)
    while q_pos < target:
        if q_open is not None:
            if len(q_open) == 1 and (q_is_fstring or q_open == '"'):
                close_re = _FSTRING_CLOSE_RE[q_open] if q_is_fstring else _DQ_SHELL_CLOSE_RE
                cm = close_re.search(text, q_pos, target)
            else:
                cm = _QUOTE_CLOSE_RE[q_open].search(text, q_pos, target)
            if cm is None:
                return target, q_open, q_is_fstring, None
            tok_c = cm.group(0)
            if tok_c == "\\":
                q_pos = min(cm.end() + 1, target)
                continue
            if tok_c in ("{", "${", "$("):
                start_c = cm.start()
                if tok_c == "{" and text.startswith("{{", start_c):
                    q_pos = min(start_c + 2, target)
                    continue
                open_idx = start_c if tok_c == "{" else start_c + 1
                # Only probe for nested-quote brackets if `q_open` appears later on the line.
                # A single-quoted string never spans lines, even when catching up over several.
                q_le = min(le, matcher.state.line_end_at(open_idx))
                next_q = matcher.state.next_delim(q_open, open_idx + 1)
                if next_q < q_le and depth < _MAX_NESTED_INTERPOLATION:
                    m_end, exhausted = -1, True
                    if next_q < open_idx + _NEAR_BRACKET_SPAN or matcher.has_budget(open_idx):
                        m_end, exhausted = matcher.find(
                            open_idx, q_le, outer_q=q_open, allow_same_quote=True
                        )
                    if exhausted and next_q < target:
                        # Undecidable: fail closed by allowing nested quotes at `target`.
                        return target, q_open, True, None
                    if m_end >= 0:
                        if m_end < target:
                            q_pos = m_end + 1
                            continue
                        # `target` lies inside this balanced interpolation expression.
                        resume = (m_end + 1, q_open, q_is_fstring)
                        pos2, open2, f2, _ = _advance_outer_quote(
                            text,
                            open_idx + 1,
                            None,
                            target,
                            cur_lstart=cur_lstart,
                            q_is_fstring=False,
                            last_tq=last_tq,
                            ignore_triple=True,
                            line_end=m_end,
                            matcher=matcher,
                            depth=depth + 1,
                        )
                        return pos2, open2, f2, resume
                q_pos = cm.end()
                continue
            q_open = None
            q_is_fstring = False
            q_pos = cm.end()
            continue

        om = _QUOTE_SCAN_RE.search(text, q_pos, target)
        if om is None:
            return target, None, False, None
        tok = om.group(0)
        start = om.start()
        q_pos = om.end()
        if tok in ("\n", "\\"):
            continue
        if tok == "#":
            if start < cur_lstart and (start == 0 or text[start - 1] in " \t\n\r"):
                nl = text.find("\n", q_pos, target)
                if nl < 0:
                    return target, None, False, None
                q_pos = nl + 1
            continue
        if len(tok) == 3 and (ignore_triple or last_tq is None or last_tq.get(tok, -1) < q_pos):
            continue
        if start >= cur_lstart:
            line_start = cur_lstart
        elif start == 0:
            line_start = 0
        else:
            nl_before = text.rfind("\n", max(0, start - 3), start)
            line_start = 0 if nl_before < 0 else nl_before + 1
        prev_is_ident = start > 0 and (text[start - 1].isalnum() or text[start - 1] == "_")
        if prev_is_ident and not _is_python_str_prefix(text, line_start, start):
            continue
        if (
            tok == "'"
            and start > 0
            and text[start - 1] in "&<,"
            and _RUST_LIFETIME_RE.match(text, start) is not None
        ):
            continue
        q_open = tok
        q_is_fstring = len(tok) == 1 and _is_python_fstring_prefix(text, line_start, start)
    return target, q_open, q_is_fstring, None


def _is_closing_delim_line(raw: str) -> bool:
    """Return True if ``raw`` starts with a closing bracket/comment delimiter, not a secret."""
    if not raw or raw.startswith(("#", "//")):
        return True
    if raw[0] in "}])":
        first_tok = raw.split(None, 1)[0]
        return not any(ch.isalnum() for ch in first_tok)
    return False


def _split_top_level_args(inner: str) -> list[str]:
    """Split bracket/call arguments on top-level commas (respecting quotes & nested brackets)."""
    args: list[str] = []
    depth = 0
    in_quote: str | None = None
    start = 0
    i = 0
    n = len(inner)
    while i < n:
        ch = inner[i]
        if in_quote is not None:
            if len(in_quote) == 2:
                qch = in_quote[1]
                if ch == "\\" and i + 1 < n:
                    nxt = inner[i + 1]
                    if nxt == qch:
                        in_quote = None
                        i += 2
                        continue
                    if nxt == "\\":
                        if i + 3 < n and inner[i + 2] == "\\" and inner[i + 3] in (qch, "\\"):
                            i += 4
                            continue
                        if i + 2 < n:
                            i += 3
                            continue
                    i += 2
                    continue
                i += 1
                continue
            if ch == "\\":
                i += 2
                continue
            if ch == in_quote:
                in_quote = None
            i += 1
            continue
        if ch == "\\" and i + 1 < n:
            nxt = inner[i + 1]
            if nxt == "\\":
                i += 2
                continue
            if nxt in ('"', "'"):
                in_quote = "\\" + nxt
                i += 2
                continue
        if ch in ('"', "'", "`"):
            in_quote = ch
        elif ch in ("(", "[", "{"):
            depth += 1
        elif ch in (")", "]", "}"):
            if depth > 0:
                depth -= 1
        elif ch == "," and depth == 0:
            part = inner[start:i].strip()
            if part:
                args.append(part)
            start = i + 1
        i += 1
    tail = inner[start:].strip()
    if tail:
        args.append(tail)
    return args


def _is_benign_lookup_key_literal(lit: str) -> bool:
    """Return True if a quoted literal looks like an ordinary env/config lookup key name."""
    if not lit or _is_already_redacted_value(lit):
        return True
    if _LOOKUP_KEY_LITERAL_RE.match(lit) is None:
        return False
    if _looks_like_secret_lhs(lit):
        return False
    return all(not (seg and _looks_like_secret_lhs(seg)) for seg in re.split(r"[/:]+", lit))


def _extract_quoted_literal_value(expr: str) -> str | None:
    """If ``expr`` is a single quoted string literal, return its inner text; else ``None``."""
    m = _QUOTED_LIT_SCAN_RE.fullmatch(expr)
    if m is not None:
        quoted = m.group(1)
        return quoted[1:-1]
    if len(expr) >= 4 and (
        (expr.startswith('\\"') and expr.endswith('\\"'))
        or (expr.startswith("\\'") and expr.endswith("\\'"))
    ):
        qch = expr[1]
        i = 2
        end = len(expr) - 2
        while i < end:
            if expr[i] == "\\":
                if i + 1 < end and expr[i + 1] == qch:
                    return None
                if i + 3 < end and expr[i + 1 : i + 3] == "\\\\" and expr[i + 3] in (qch, "\\"):
                    i += 4
                    continue
                i += 2
                continue
            i += 1
        return expr[2:end]
    return None


def _is_expr_tail_valid(tail: str, outer_q: str | None) -> bool:
    """Return True if ``tail`` after a balanced expr starts with a valid delimiter or outer quote."""
    if not tail or tail[0] in _CODE_POSTFIX_STARTS:
        return True
    if outer_q is not None:
        if len(outer_q) == 1 and tail[0] == outer_q:
            return True
        if len(outer_q) == 3 and tail.startswith(outer_q):
            return True
        if outer_q in ('"', "'") and tail.startswith(("\\n", "\\r", "\\t")):
            return True
    return False


def _allow_same_type_nested_quote(
    line_rest: str, outer_q: str | None, outer_is_fstring: bool
) -> bool:
    """Return True if ``line_rest`` may legitimately nest unescaped ``outer_q`` quotes."""
    if outer_q is None or len(outer_q) != 1 or not line_rest:
        return False
    if outer_is_fstring and line_rest[0] == "{" and not line_rest.startswith("{{"):
        return True
    return outer_q == '"' and line_rest.startswith(("${", "$("))


def _has_call_or_subscript_head(line_rest: str) -> bool:
    """Return True if ``line_rest`` starts with an identifier path followed by ``(`` or ``[``."""
    head_m = _CODE_CALL_HEAD_RE.match(line_rest)
    if head_m is None:
        return False
    idx = head_m.end()
    return idx < len(line_rest) and line_rest[idx] in ("(", "[")


def _rejected_expr_span_end(
    line_rest: str, outer_q: str | None, *, allow_same_quote: bool = False
) -> int:
    """If ``line_rest`` starts with a balanced call/bracket/``${...}`` expr, return its end."""
    if not line_rest:
        return -1
    open_idx = -1
    if line_rest.startswith(("${", "$(")):
        open_idx = 1
    elif line_rest[0] in ("(", "[", "{"):
        open_idx = 0
    else:
        head_m = _CODE_CALL_HEAD_RE.match(line_rest)
        if head_m is not None:
            idx = head_m.end()
            if idx < len(line_rest) and line_rest[idx] in ("(", "["):
                open_idx = idx
    if open_idx < 0:
        return -1
    close_idx = _find_matching_bracket(
        line_rest, open_idx, outer_q=outer_q, allow_same_quote=allow_same_quote
    )
    if close_idx < 0:
        return -1
    tail = line_rest[close_idx + 1 :]
    if not _is_expr_tail_valid(tail, outer_q):
        return -1
    return close_idx + 1


def _scan_secret_expr_token_end(
    state: _ScanState,
    val_pos: int,
    le: int,
    op: str,
    outer_q: str | None,
    outer_tq: str | None,
    *,
    outer_is_fstring: bool,
    matcher: _BracketMatcher,
    outer_limit: int | None,
) -> int:
    """Scan a secret value beginning with a balanced expression, including any trailing tail.

    Consumes nested-quote expressions (PEP 701 f-string ``{...}`` and shell
    ``${...}``/``$(...)``) plus any contiguous non-delimiter tail characters
    (``@``, ``{``, ``$``, ``_``, ``'``, etc.) up to a token boundary or the
    closing outer quote, without leaking trailing fragments or eating code after
    the closing outer quote. Returns ``-1`` if no balanced expression starts at
    ``val_pos``. If the matcher's linear budget is spent, fails closed by consuming
    through the last closer on the line rather than leaking the expression's tail.
    """
    text = state.text

    def match(idx: int, allow_same_quote: bool) -> int:
        bound = le if allow_same_quote or outer_limit is None else outer_limit
        close, exhausted = matcher.find(
            idx, bound, outer_q=outer_q, allow_same_quote=allow_same_quote
        )
        if exhausted:
            close = text.rfind(_OPENER_TO_CLOSER[text[idx]], idx + 1, bound)
        return close

    if val_pos >= le:
        return -1
    open_idx = -1
    allow_sq = False
    if text.startswith(("${", "$("), val_pos):
        open_idx = val_pos + 1
        allow_sq = outer_q == '"'
    elif text[val_pos] in ("(", "[", "{"):
        open_idx = val_pos
        allow_sq = outer_is_fstring and text[val_pos] == "{" and not text.startswith("{{", val_pos)
    else:
        head_m = _CODE_CALL_HEAD_RE.match(text, val_pos, min(le, val_pos + 128))
        if head_m is not None and head_m.end() < le and text[head_m.end()] in ("(", "["):
            open_idx = head_m.end()
    if open_idx < 0:
        return -1
    close_idx = match(open_idx, allow_sq)
    if close_idx < 0:
        return -1

    stop_chars = " \t\r\n,;&" if op != ":" else " \t\r\n,;"
    outer_single = outer_q if outer_q is not None and len(outer_q) == 1 else None
    p = close_idx + 1
    last_expr_end = p
    while p < le:
        ch = text[p]
        if outer_tq is not None and text.startswith(outer_tq, p):
            break
        if outer_single is not None and ch == outer_single:
            break
        if ch in stop_chars:
            break
        if ch == "\\":
            if outer_single in ('"', "'") and p + 1 < le and text[p + 1] in ("n", "r", "t"):
                break
            if p + 1 < le:
                p += 2
                continue
            p += 1
            break
        nxt_open = -1
        nxt_allow_sq = False
        if outer_is_fstring and ch == "{" and not text.startswith("{{", p):
            nxt_open, nxt_allow_sq = p, True
        elif text.startswith(("${", "$("), p):
            nxt_open, nxt_allow_sq = p + 1, outer_q == '"'
        elif ch in ("(", "[", "{"):
            nxt_open = p
        if nxt_open >= 0:
            nxt_close = match(nxt_open, nxt_allow_sq)
            if nxt_close >= 0:
                p = nxt_close + 1
                last_expr_end = p
                continue
        p += 1

    # Trim unmatched trailing closers/punctuation only after the last matched expr.
    if p > last_expr_end and text[p - 1] in _CLOSER_OR_PUNCT:
        tail_seg = text[last_expr_end:p]
        trimmed_tail = _strip_unmatched_closers(tail_seg)
        p = last_expr_end + len(trimmed_tail)
    return p


def _is_code_bracket_expr(
    line_rest: str,
    *,
    _depth: int = 0,
    outer_q: str | None = None,
    allow_same_quote: bool = False,
) -> bool:
    """Return True if ``line_rest`` starts with a recognizable code construct using ``()[]{}``."""
    if not line_rest or _depth > 3:
        return False
    first = line_rest[0]
    if first in ("(", "[", "{"):
        after_first = line_rest[1:].lstrip(" \t\r")
        if not after_first or after_first.startswith(("#", "//")):
            return True
        close_idx = _find_matching_bracket(
            line_rest, 0, outer_q=outer_q, allow_same_quote=allow_same_quote
        )
        if close_idx < 0:
            return False
        tail = line_rest[close_idx + 1 :]
        if not _is_expr_tail_valid(tail, outer_q):
            return False
        inner = line_rest[1:close_idx].strip()
        if first == "{":
            direct_lit = _extract_quoted_literal_value(inner)
            if direct_lit is not None:
                return not direct_lit or _is_already_redacted_value(direct_lit)
        if inner and not inner.startswith(("{", "[", "(")) and _looks_like_secret_lhs(inner):
            return False
        if _has_call_or_subscript_head(inner):
            inner_check = inner
            if (
                first == "{"
                and len(inner_check) >= 2
                and inner_check[-2] == "!"
                and inner_check[-1] in "rsa"
            ):
                inner_check = inner_check[:-2].rstrip(" \t")
            if not _is_code_bracket_expr(inner_check, _depth=_depth + 1):
                return False
        for qm in _QUOTED_LIT_SCAN_RE.finditer(inner):
            if not _is_benign_lookup_key_literal(qm.group(1)[1:-1]):
                return False
        return True

    head_m = _CODE_CALL_HEAD_RE.match(line_rest)
    if head_m is None:
        return False
    open_idx = head_m.end()
    if open_idx >= len(line_rest) or line_rest[open_idx] not in ("(", "["):
        return False
    after_open = line_rest[open_idx + 1 :].lstrip(" \t\r")
    if not after_open or after_open.startswith(("#", "//")):
        return True
    close_idx = _find_matching_bracket(line_rest, open_idx, outer_q=outer_q)
    if close_idx < 0:
        return False
    tail = line_rest[close_idx + 1 :]
    if not _is_expr_tail_valid(tail, outer_q):
        return False
    inner = line_rest[open_idx + 1 : close_idx].strip()
    bare_inner = bool(inner) and not any(c in inner for c in " \t,\"'().")
    if bare_inner and _looks_like_secret_lhs(inner):
        return False
    callee = head_m.group(0)
    if (
        bare_inner
        and len(inner) >= 3
        and "." not in callee
        and "::" not in callee
        and "_" not in callee
        and (
            _looks_like_secret_lhs(callee)
            or (
                len(callee) <= 5
                and any(c.isupper() for c in callee)
                and any(c.islower() for c in callee)
                and any(c.isdigit() for c in callee)
            )
        )
    ):
        return False
    if inner:
        for arg_idx, arg in enumerate(_split_top_level_args(inner)):
            kw_name = ""
            val_expr = arg
            kw_m = _KW_ARG_PREFIX_RE.match(arg)
            if kw_m is not None:
                kw_name = kw_m.group(1).lower()
                val_expr = arg[kw_m.end() :].strip()
            lit = _extract_quoted_literal_value(val_expr)
            if lit is not None:
                if not lit or _is_already_redacted_value(lit):
                    continue
                if arg_idx >= 1 or kw_name in _FALLBACK_KW_NAMES:
                    return False
                if not _is_benign_lookup_key_literal(lit):
                    return False
            elif _has_call_or_subscript_head(val_expr):
                if not _is_code_bracket_expr(val_expr, _depth=_depth + 1):
                    return False
            else:
                for qm in _QUOTED_LIT_SCAN_RE.finditer(val_expr):
                    sub_lit = qm.group(1)[1:-1]
                    if not sub_lit or _is_already_redacted_value(sub_lit):
                        continue
                    if (
                        arg_idx >= 1
                        or kw_name in _FALLBACK_KW_NAMES
                        or not _is_benign_lookup_key_literal(sub_lit)
                    ):
                        return False
                if _looks_like_secret_lhs(val_expr):
                    return False
    return True


def _is_bare_shell_var_ref(expr: str) -> bool:
    """Return True if ``expr`` is a bare ``$VAR`` or ``${VAR}`` variable reference."""
    if _SHELL_VAR_RE.match(expr) is not None:
        return not _looks_like_secret_lhs(expr[1:])
    m = _SHELL_BRACE_FULL_RE.match(expr)
    return m is not None and not _looks_like_secret_lhs(m.group(1))


def _has_shell_expansion(word: str) -> bool:
    """Return True if a shell word has an unescaped ``$``/backtick expansion outside ``'...'``."""
    for m in _SHELL_EXPANSION_RE.finditer(word):
        if m.group("exp") is not None:
            return True
        dq = m.group("dq")
        if dq is not None and any(d.group("exp") for d in _DQ_EXPANSION_RE.finditer(dq)):
            return True
    return False


def _is_literal_echo_substitution(
    line_rest: str, *, outer_q: str | None = None, allow_same_quote: bool = False
) -> bool:
    """Return True if ``line_rest`` is ``$(echo ...)``/``$(printf ...)`` printing a literal."""
    if not line_rest.startswith("$("):
        return False
    cmd_m = _ECHO_CMD_RE.match(line_rest, 2)
    if cmd_m is None:
        return False
    close_idx = _find_matching_bracket(
        line_rest, 1, outer_q=outer_q, allow_same_quote=allow_same_quote
    )
    if close_idx < 0:
        return False
    pos = cmd_m.end()
    is_format = cmd_m.group(1) == "printf"
    in_flags = True
    while pos < close_idx:
        if line_rest[pos] in " \t":
            pos += 1
            continue
        word_m = _SHELL_WORD_RE.match(line_rest, pos, close_idx)
        if word_m is None:
            return False
        pos = word_m.end()
        raw = word_m.group(0)
        word = raw.replace('"', "").replace("'", "")
        if in_flags and _ECHO_FLAG_RE.fullmatch(word) is not None:
            continue
        in_flags = False
        skip_format, is_format = is_format and "%" in word, False
        if (
            len(word) >= 4
            and not skip_format
            and not _has_shell_expansion(raw)
            and not _is_already_redacted_value(word)
        ):
            return True
    return False


def _is_leading_symbol_non_secret(
    val: str,
    line_rest: str,
    *,
    outer_q: str | None = None,
    allow_same_quote: bool = False,
) -> bool:
    """Return True if a token starting with ``$%&*<`` is a real placeholder/code expression."""
    first = val[0]
    if first == "$":
        if line_rest.startswith("${"):
            close_idx = _find_matching_bracket(
                line_rest, 1, outer_q=outer_q, allow_same_quote=allow_same_quote
            )
            if close_idx >= 0:
                tail = line_rest[close_idx + 1 :]
                if not _is_expr_tail_valid(tail, outer_q):
                    return False
                inner = line_rest[2:close_idx]
                name_m = _SHELL_BRACE_NAME_RE.match(inner)
                if name_m is None or _looks_like_secret_lhs(name_m.group(1)):
                    return False
                rest = inner[name_m.end() :]
                if not rest:
                    return True
                op_m = _SHELL_PARAM_OP_RE.match(rest)
                if op_m is None:
                    return False
                operand = rest[op_m.end() :]
                return not operand or _is_bare_shell_var_ref(operand)
            return False
        if line_rest.startswith("$("):
            close_idx = _find_matching_bracket(
                line_rest, 1, outer_q=outer_q, allow_same_quote=allow_same_quote
            )
            if close_idx >= 0:
                tail = line_rest[close_idx + 1 :]
                return _is_expr_tail_valid(tail, outer_q)
            return False
        return _SHELL_VAR_RE.match(val) is not None and not _looks_like_secret_lhs(val[1:])
    if first == "%":
        return _is_pct_format_spec(val) or _WIN_ENV_RE.match(val) is not None
    if first == "&":
        after = val[1:].lower()
        if after in _KNOWN_TYPE_NAMES or after.startswith(_CODE_EXPR_PREFIXES):
            return True
        if line_rest.startswith(("&'", "&mut ", "&[")):
            return True
        return _SIMPLE_REF_RE.match(val) is not None
    if first == "*":
        return all(ch == "*" for ch in val) or _SIMPLE_DEREF_RE.match(val) is not None
    if first == "<":
        close_idx = _find_matching_bracket(line_rest, 0, outer_q=outer_q)
        if close_idx < 0:
            return False
        tail = line_rest[close_idx + 1 :]
        return _is_expr_tail_valid(tail, outer_q)
    return False


def _is_yaml_block_scalar_header(text: str, val_pos: int, line_end: int) -> bool:
    """Return True if ``text[val_pos:line_end]`` is a YAML ``|`` or ``>`` block scalar header."""
    m = _YAML_BLOCK_SCALAR_HEAD_RE.match(text, val_pos, min(line_end, val_pos + 64))
    if m is None:
        return False
    end = m.end()
    if end == line_end:
        return True
    if text[end] == "\r" and end + 1 == line_end:
        return True
    return text[end] == "#" and end > val_pos and text[end - 1] in " \t"


def _is_shell_pwd_path(key_name: str, val: str) -> bool:
    """Return True if ``key_name`` is ``pwd``/``PWD`` and ``val`` is a POSIX shell path."""
    if key_name == "PWD":
        return val in (".", "..", "~", "/") or _SHELL_PATH_RE.match(val) is not None
    if key_name.lower() == "pwd":
        return _MULTI_SEG_PATH_RE.match(val) is not None
    return False


def _classify_cred_name(name: str) -> str | None:
    """Return ``'exact_pw_secret'``, ``'strong'``, ``'token'``, or ``None``."""
    lower = name.lower()
    if lower in ("password", "secret"):
        return "exact_pw_secret"
    if lower == "token":
        return "token"
    if lower in _STRONG_CRED_STEMS:
        return "strong"
    norm = _CAMEL_1_RE.sub(r"\1_\2", _CAMEL_2_RE.sub(r"\1_\2", name)).replace("-", "_").lower()
    if norm in _STRONG_CRED_STEMS:
        return "strong"
    parts = [p for p in norm.split("_") if p]
    if not parts:
        return None
    if parts[-1] in _NON_CREDENTIAL_SUFFIXES:
        return None
    if parts[-1] == "pwd" and len(parts) >= 2 and parts[-2] in _BENIGN_PWD_PREFIXES:
        return None
    for suffix in _STRONG_SUFFIX_WORDS:
        if norm == suffix or norm.endswith("_" + suffix):
            return "strong"
    if len(parts) >= 2 and parts[-1] in (
        "v1",
        "v2",
        "v3",
        "prod",
        "dev",
        "staging",
        "primary",
        "hex",
        "val",
        "value",
    ):
        stem_parts = parts[:-1]
        if (
            stem_parts[-1] == "pwd"
            and len(stem_parts) >= 2
            and stem_parts[-2] in _BENIGN_PWD_PREFIXES
        ):
            return None
        stem = "_".join(stem_parts)
        if stem in _STRONG_CRED_STEMS or any(stem.endswith("_" + s) for s in _STRONG_SUFFIX_WORDS):
            return "strong"
    return None


def _is_already_redacted_value(raw: str) -> bool:
    stripped = raw.lstrip(" \t")
    if stripped.startswith(('\\"', "\\'")):
        stripped = stripped[2:]
    elif stripped.startswith(('"""', "'''")):
        stripped = stripped[3:]
    elif stripped.startswith(('"', "'", "`")):
        stripped = stripped[1:]
    return stripped.startswith("[REDACTED")


def _is_non_secret_unquoted_value(
    val: str,
    kind: str,
    op: str,
    *,
    line_rest: str = "",
) -> bool:
    """Return True if an unquoted RHS value is ordinary code, a type annotation, or a non-secret."""
    if not val:
        return True
    if _is_already_redacted_value(val):
        return True
    rest = line_rest or val
    if val[0] in "$%&*<":
        if _is_literal_echo_substitution(rest):
            return False
        if val[0] == "$" and rest.startswith("${"):
            return _is_leading_symbol_non_secret(val, rest)
        if _is_leading_symbol_non_secret(val, rest):
            return True
    elif val[0] in "{[(":
        return _is_code_bracket_expr(rest)
    lower = val.lower()
    if op == ":" and (lower in _TYPE_OR_LITERAL_NON_SECRETS or lower in _CODE_KEYWORDS):
        return True
    if op == ":" and val.startswith(
        (
            "Option<",
            "Result<",
            "Vec<",
            "Box<",
            "Arc<",
            "Optional[",
            "Union[",
            "Sequence[",
            "Mapping[",
        )
    ):
        t_end, _ = _parse_type_expr(rest, 0, 0)
        if t_end > 0 and (t_end >= len(rest) or rest[t_end] in " \t\r\n,;)]}:"):
            return True
    if lower in ("true", "false", "none", "null", "nil", "undefined"):
        return True
    if _has_call_or_subscript_head(rest):
        if _is_code_bracket_expr(rest):
            return True
    else:
        if "::" in val or "->" in val or "=>" in val:
            return True
        if lower.startswith(_CODE_EXPR_PREFIXES):
            return True
    digits_core = val.rstrip(".:")
    if digits_core.isdigit():
        return len(digits_core) < 4
    if kind == "token":
        if len(val) < 6 or lower in _TYPE_OR_LITERAL_NON_SECRETS or lower in _CODE_KEYWORDS:
            return True
    elif kind == "strong" and (len(val) < 4 or lower in _TYPE_OR_LITERAL_NON_SECRETS):
        return True
    return False


def _is_non_secret_unquoted_span(
    state: _ScanState,
    val_pos: int,
    trimmed_end: int,
    kind: str,
    op: str,
    line_rest: str,
    *,
    outer_q: str | None = None,
    allow_same_quote: bool = False,
) -> bool:
    """O(1)-amortized span version of ``_is_non_secret_unquoted_value`` (no O(L) slicing)."""
    val_len = trimmed_end - val_pos
    if val_len <= 0:
        return True
    text = state.text
    head = text[val_pos : min(trimmed_end, val_pos + 256)]
    if _is_already_redacted_value(head):
        return True
    rest = line_rest or head
    first = text[val_pos]
    if first in "$%&*<":
        if first == "$" and rest.startswith("${"):
            return _is_leading_symbol_non_secret(
                head, rest, outer_q=outer_q, allow_same_quote=allow_same_quote
            )
        if first == "$" and _is_literal_echo_substitution(
            rest, outer_q=outer_q, allow_same_quote=allow_same_quote
        ):
            return False
        if (first == "$" and rest.startswith("$(")) or first == "<":
            if _is_leading_symbol_non_secret(
                head, rest, outer_q=outer_q, allow_same_quote=allow_same_quote
            ):
                return True
        elif first == "%":
            if val_len <= 64 and _is_leading_symbol_non_secret(head, rest, outer_q=outer_q):
                return True
        elif val_len <= 256 and _is_leading_symbol_non_secret(head, rest, outer_q=outer_q):
            return True
    elif first in "{[(":
        return _is_code_bracket_expr(rest, outer_q=outer_q, allow_same_quote=allow_same_quote)
    head_lower = head[:16].lower()
    if val_len <= 16:
        if op == ":" and (
            head_lower in _TYPE_OR_LITERAL_NON_SECRETS or head_lower in _CODE_KEYWORDS
        ):
            return True
        if head_lower in ("true", "false", "none", "null", "nil", "undefined"):
            return True
    if op == ":" and head.startswith(
        (
            "Option<",
            "Result<",
            "Vec<",
            "Box<",
            "Arc<",
            "Optional[",
            "Union[",
            "Sequence[",
            "Mapping[",
        )
    ):
        t_end, _ = _parse_type_expr(rest, 0, 0)
        if t_end > 0 and (t_end >= len(rest) or rest[t_end] in " \t\r\n,;)]}:"):
            return True
    if _has_call_or_subscript_head(rest):
        if _is_code_bracket_expr(rest, outer_q=outer_q):
            return True
    else:
        if (
            state.next_delim("::", val_pos) + 2 <= trimmed_end
            or state.next_delim("->", val_pos) + 2 <= trimmed_end
            or state.next_delim("=>", val_pos) + 2 <= trimmed_end
        ):
            return True
        if head_lower.startswith(_CODE_EXPR_PREFIXES):
            return True
    if val_len <= 16:
        digits_core = head.rstrip(".:")
        if digits_core.isdigit():
            return len(digits_core) < 4
    if kind == "token":
        if val_len < 6 or (
            val_len <= 16
            and (head_lower in _TYPE_OR_LITERAL_NON_SECRETS or head_lower in _CODE_KEYWORDS)
        ):
            return True
    elif kind == "strong" and (
        val_len < 4 or (val_len <= 16 and head_lower in _TYPE_OR_LITERAL_NON_SECRETS)
    ):
        return True
    return False


def _consume_parenthesized_strings(
    state: _ScanState, open_paren: int, *, limit: int | None = None
) -> int:
    """If ``text[open_paren] == '('`` holds only string literals (+ comments/concat), return end."""
    text = state.text
    n = state.n if limit is None else min(state.n, limit)
    p = open_paren + 1
    saw_string = False
    while p < n:
        while p < n and text[p] in " \t\r\n+\\":
            if text[p] == "\n":
                p = min(state.skip_blank_and_comment_lines(p + 1), n)
                if p < n and text[p] in "+-" and not text.startswith(("+++", "---"), p):
                    p += 1
                continue
            p += 1
        if p < n and text[p] == "#":
            le = min(state.line_end_at(p), n)
            p = n if le >= n else le + 1
            continue
        if p >= n:
            return -1
        if text[p] == ")":
            return p + 1 if saw_string else -1
        str_p = p
        pref_m = _STR_PREFIX_RE.match(text, str_p)
        if pref_m is not None:
            str_p = pref_m.end()
        if str_p >= n or text[str_p] not in ('"', "'", "`"):
            return -1
        qch = text[str_p]
        q = qch * 3 if qch in ('"', "'") and text.startswith(qch * 3, str_p) else qch
        val_start = str_p + len(q)
        if val_start > n:
            return -1
        le = min(state.line_end_at(val_start), n)
        close_pos = _find_same_line_close(text, val_start, le, q)
        if close_pos < 0 and le < n:
            close_pos = state.find_closing_quote(q, le, limit=n)
        if close_pos < 0:
            return -1
        saw_string = True
        p = close_pos + len(q)
    return -1


def _consume_yaml_block_scalar(
    state: _ScanState, line_end: int, base_diff: str, base_indent: int
) -> int:
    """Consume all lines belonging to a YAML ``|`` or ``>`` block scalar."""
    text = state.text
    n = state.n
    cur = line_end - 1 if line_end > 0 and text[line_end - 1] == "\r" else line_end
    le = line_end
    while le < n:
        nxt = state.skip_blank_lines(le + 1)
        if nxt >= n:
            break
        c_diff, c_indent, _ = state.line_indent(nxt)
        if c_indent <= base_indent:
            break
        if base_diff and c_diff and c_diff != base_diff:
            break
        c_le = state.line_end_at(nxt)
        cur = c_le - 1 if c_le > nxt and text[c_le - 1] == "\r" else c_le
        le = c_le
    return cur


_NEXT_LINE_CODE_PREFIXES: Final[tuple[str, ...]] = (
    "cls.",
    "log.",
    "logger.",
    "logging.",
    "cfg.",
)

_NEXT_LINE_ASSIGN_OPS: Final[frozenset[str]] = frozenset(
    {
        "=",
        "+=",
        "-=",
        "*=",
        "/=",
        "//=",
        "%=",
        "**=",
        "&=",
        "|=",
        "^=",
        "<<=",
        ">>=",
        "@=",
        ":=",
    }
)


def _strip_comment_tail(tail: str) -> str:
    """Strip a leading or whitespace-delimited ``#`` / ``//`` comment from ``tail``."""
    stripped = tail.lstrip(" \t")
    if not stripped or stripped.startswith(("#", "//")):
        return ""
    for marker in (" #", "\t#", " //", "\t//"):
        idx = stripped.find(marker)
        if idx >= 0:
            stripped = stripped[:idx]
    return stripped.rstrip(" \t")


def _next_line_secret_end(
    text: str,
    c_start: int,
    c_le: int,
    kind: str,
    key_name: str,
) -> int:
    """Return the end offset of a next-line secret token or quoted literal, or ``-1``."""
    line_end = c_le - 1 if c_le > c_start and text[c_le - 1] == "\r" else c_le
    raw = text[c_start:line_end].rstrip(" \t")
    if _is_closing_delim_line(raw):
        return -1
    if _is_already_redacted_value(raw):
        return -1
    if _is_inline_kv_header(raw):
        return -1

    if raw[0] in ('"', "'", "`"):
        qch = raw[0]
        if qch in ('"', "'") and raw.startswith(qch * 3):
            return -1
        close_idx = _find_same_line_close(raw, 1, len(raw), qch)
        if close_idx >= 0:
            inner = raw[1:close_idx]
            tail = _strip_comment_tail(raw[close_idx + 1 :])
            if tail and (
                tail.startswith((":", "=", "[", "==", "!=", "+="))
                or (
                    tail.startswith(".")
                    and len(tail) >= 2
                    and (tail[1].isalpha() or tail[1] == "_")
                )
            ):
                return -1
            if not inner or _is_already_redacted_value(inner):
                return -1
            if (kind == "token" and not inner.isdigit() and len(inner) < 6) or len(inner) < 4:
                return -1
            if _is_shell_pwd_path(key_name, inner):
                return -1
            return c_start + close_idx + 1
        inner = raw[1:]
        if not inner or any(ch.isspace() for ch in inner) or _is_already_redacted_value(inner):
            return -1
        if (kind == "token" and not inner.isdigit() and len(inner) < 6) or len(inner) < 4:
            return -1
        if _is_shell_pwd_path(key_name, inner):
            return -1
        return c_start + len(raw)

    sp_idx = -1
    for idx, ch in enumerate(raw):
        if ch in " \t":
            sp_idx = idx
            break
    if sp_idx < 0:
        raw_tok = raw
        rest = ""
    else:
        raw_tok = raw[:sp_idx]
        rest = _strip_comment_tail(raw[sp_idx:])

    tok = _strip_unmatched_closers(raw_tok)
    if len(tok) < 4 or not any(ch.isalnum() for ch in tok):
        return -1
    tok_no_trail_eq = tok.rstrip(".=")
    if "==" in tok_no_trail_eq or any(op_tok in tok for op_tok in _CODE_BINARY_OPS):
        return -1
    if tok.lower().startswith(_NEXT_LINE_CODE_PREFIXES):
        return -1
    if _is_non_secret_unquoted_value(tok, kind, ":", line_rest=raw[:256]) or _is_shell_pwd_path(
        key_name, tok
    ):
        return -1
    if rest:
        if (
            raw_tok.endswith(",")
            and _TUPLE_LHS_TOK_RE.match(tok) is not None
            and not _looks_like_secret_lhs(tok)
            and _TUPLE_UNPACK_REST_RE.match(rest) is not None
        ):
            return -1
        second_tok = rest.split(None, 1)[0]
        if (
            second_tok in _NEXT_LINE_ASSIGN_OPS
            and _TUPLE_LHS_TOK_RE.match(tok) is not None
            and not _looks_like_secret_lhs(tok)
        ):
            return -1
    return c_start + len(tok)


def _consume_indented_block_value(
    state: _ScanState,
    line_end: int,
    base_diff: str,
    base_indent: int,
    *,
    kind: str = "exact_pw_secret",
    key_name: str = "",
) -> int:
    """Consume a YAML/INI value that starts on the next indented line (``password:\\n  val``)."""
    text = state.text
    n = state.n
    le = line_end
    cur = -1
    while le < n:
        nxt = state.skip_blank_lines(le + 1)
        if nxt >= n:
            break
        c_diff, c_indent, c_start = state.line_indent(nxt)
        if base_diff and c_diff and c_diff != base_diff:
            break
        c_le = state.line_end_at(nxt)
        if c_indent <= base_indent:
            if cur < 0:
                secret_end = _next_line_secret_end(text, c_start, c_le, kind, key_name)
                if secret_end > c_start:
                    cur = secret_end
            break
        content = text[c_start:c_le].rstrip("\r").strip()
        if _is_closing_delim_line(content):
            break
        if _is_inline_kv_header(content):
            break
        first_word = content.split(None, 1)[0].rstrip(":(").lower()
        if first_word in _CODE_KEYWORDS:
            break
        if _is_already_redacted_value(content):
            break
        cur = c_le - 1 if c_le > c_start and text[c_le - 1] == "\r" else c_le
        le = c_le
    return cur


class _TokEndState:
    """Monotone trailing-run and bracket-balance state for one active ``tok_end``."""

    __slots__ = (
        "b_brace",
        "b_brack",
        "b_paren",
        "bal_pos",
        "run_pos_brace",
        "run_pos_brack",
        "run_pos_paren",
        "run_start",
        "tok_end",
    )

    def __init__(self, text: str, val_pos: int, tok_end: int) -> None:
        self.tok_end = tok_end
        self.run_pos_paren: list[int] = []
        self.run_pos_brack: list[int] = []
        self.run_pos_brace: list[int] = []
        ri = tok_end - 1
        while ri >= val_pos and text[ri] in _CLOSER_OR_PUNCT:
            rch = text[ri]
            if rch == ")":
                self.run_pos_paren.append(ri)
            elif rch == "]":
                self.run_pos_brack.append(ri)
            elif rch == "}":
                self.run_pos_brace.append(ri)
            ri -= 1
        self.run_start = ri + 1
        self.bal_pos = -1
        self.b_paren = 0
        self.b_brack = 0
        self.b_brace = 0


class _UnquotedTokenCache:
    """Monotone O(N)-total cache for unquoted token bounds and trailing-closer trimming."""

    __slots__ = (
        "_alnum_cache",
        "_prev_non_ws_cache",
        "_quote_close_cache",
        "_raw_quote_close_cache",
        "_state",
        "_stop_colon_cache",
        "_stop_eq_cache",
        "_tok_end_cache",
    )

    def __init__(self, state: _ScanState) -> None:
        self._state = state
        self._alnum_cache: tuple[int, int, int] = (-1, 0, -1)
        self._prev_non_ws_cache: tuple[int, str] = (-1, "")
        self._stop_eq_cache: tuple[int, int] = (0, -1)
        self._stop_colon_cache: tuple[int, int] = (0, -1)
        self._quote_close_cache: dict[str, tuple[int, int, int]] = {}
        self._raw_quote_close_cache: dict[str, tuple[int, int, int]] = {}
        self._tok_end_cache: dict[int, _TokEndState] = {}

    def next_alnum_in_line(self, start: int, le: int) -> int:
        """Return index of next alphanumeric char in ``[start, le)``, or ``-1``."""
        c_le, c_from, c_found = self._alnum_cache
        if c_le == le and c_from <= start and (c_found < 0 or start <= c_found):
            return c_found
        m = _ALNUM_RE.search(self._state.text, start, le)
        found = m.start() if m is not None else -1
        self._alnum_cache = (le, start, found)
        return found

    def last_non_ws_before(self, close_q: int) -> str:
        """Return the last non-horizontal-whitespace char before ``close_q``."""
        c_pos, c_ch = self._prev_non_ws_cache
        if c_pos == close_q:
            return c_ch
        text = self._state.text
        j = close_q - 1
        while j >= 0 and text[j] in " \t\r":
            j -= 1
        ch = text[j] if j >= 0 else ""
        self._prev_non_ws_cache = (close_q, ch)
        return ch

    def is_inverted_delimiter_secret_open(
        self, quote: str, val_pos: int, lstart: int, le: int
    ) -> bool:
        """Return True if ``quote`` at ``val_pos`` opens a delimiter-prefixed secret on this line."""
        text = self._state.text
        nxt_ch = text[val_pos + 1]
        if nxt_ch in " \t\r\n":
            return False
        close_q = self.next_unescaped_quote(quote, val_pos + 1, lstart, le)
        if close_q <= val_pos + 1 or close_q >= le:
            return False
        if close_q + 1 < le and text[close_q + 1] not in _OUTER_QUOTE_AFTER:
            return False
        alnum_pos = self.next_alnum_in_line(val_pos + 1, le)
        if alnum_pos < 0 or alnum_pos >= close_q:
            return False
        return not (
            quote in ('"', "'")
            and nxt_ch in _JSON_AFTER_CLOSE_Q
            and self.last_non_ws_before(close_q) in _JSON_BEFORE_OPEN_Q
            and close_q - val_pos <= 128
            and _INTER_STRING_SEP_RE.fullmatch(text, val_pos + 1, close_q) is not None
        )

    def next_unescaped_quote(self, quote: str, val_pos: int, lstart: int, le: int) -> int:
        """Return index of next unescaped single-char ``quote`` in ``[val_pos, le)``, or ``-1``."""
        cached = self._raw_quote_close_cache.get(quote)
        if cached is not None:
            c_le, c_from, c_stop = cached
            if c_le == le and c_from <= val_pos and (c_stop < 0 or val_pos <= c_stop):
                return c_stop
        text = self._state.text
        qpos = text.find(quote, val_pos, le)
        found = -1
        while qpos >= 0:
            if not _is_escaped_at(text, lstart, qpos):
                found = qpos
                break
            qpos = text.find(quote, qpos + 1, le)
        self._raw_quote_close_cache[quote] = (le, val_pos, found)
        return found

    def _next_valid_quote_close(self, quote: str, val_pos: int, lstart: int, le: int) -> int:
        cached = self._quote_close_cache.get(quote)
        if cached is not None:
            c_le, c_from, c_stop = cached
            if c_le == le and c_from <= val_pos <= c_stop:
                return c_stop
        text = self._state.text
        qlen = len(quote)
        qpos = text.find(quote, val_pos, le)
        best = le
        while qpos >= 0:
            if not _is_escaped_at(text, lstart, qpos) and (
                qlen == 3 or qpos + 1 >= le or text[qpos + 1] in _OUTER_QUOTE_AFTER
            ):
                best = qpos
                break
            qpos = text.find(quote, qpos + 1, le)
        self._quote_close_cache[quote] = (le, val_pos, best)
        return best

    def trimmed_token_end(
        self,
        val_pos: int,
        lstart: int,
        le: int,
        op: str,
        outer_q: str | None,
        outer_tq: str | None = None,
    ) -> int:
        text = self._state.text
        if op != ":":
            c_from, c_end = self._stop_eq_cache
            if c_from <= val_pos <= c_end:
                base_end = c_end
            else:
                sm = _UNQUOTED_STOP_EQ_RE.search(text, val_pos, le)
                base_end = le if sm is None else sm.start()
                self._stop_eq_cache = (val_pos, base_end)
        else:
            c_from, c_end = self._stop_colon_cache
            if c_from <= val_pos <= c_end:
                base_end = c_end
            else:
                sm = _UNQUOTED_STOP_COLON_RE.search(text, val_pos, le)
                base_end = le if sm is None else sm.start()
                self._stop_colon_cache = (val_pos, base_end)

        tok_end = base_end
        if outer_tq is not None:
            tq_stop = self._next_valid_quote_close(outer_tq, val_pos, lstart, le)
            if tq_stop < tok_end:
                tok_end = tq_stop
        if outer_q is not None and outer_q != outer_tq:
            q_stop = self._next_valid_quote_close(outer_q, val_pos, lstart, le)
            if q_stop < tok_end:
                tok_end = q_stop

        if tok_end <= val_pos or text[tok_end - 1] not in _CLOSER_OR_PUNCT:
            return tok_end

        entry = self._tok_end_cache.get(tok_end)
        if entry is None:
            if len(self._tok_end_cache) >= 8:
                stale = [k for k in self._tok_end_cache if k < val_pos]
                for k in stale:
                    del self._tok_end_cache[k]
            entry = _TokEndState(text, val_pos, tok_end)
            self._tok_end_cache[tok_end] = entry
        if not entry.run_pos_paren and not entry.run_pos_brack and not entry.run_pos_brace:
            return val_pos if val_pos > entry.run_start else entry.run_start
        if val_pos > entry.run_start:
            return val_pos
        if entry.bal_pos < 0 or val_pos < entry.bal_pos:
            entry.b_paren = text.count(")", val_pos, tok_end) - text.count("(", val_pos, tok_end)
            entry.b_brack = text.count("]", val_pos, tok_end) - text.count("[", val_pos, tok_end)
            entry.b_brace = text.count("}", val_pos, tok_end) - text.count("{", val_pos, tok_end)
            entry.bal_pos = val_pos
        elif val_pos > entry.bal_pos:
            bp = entry.bal_pos
            entry.b_paren -= text.count(")", bp, val_pos) - text.count("(", bp, val_pos)
            entry.b_brack -= text.count("]", bp, val_pos) - text.count("[", bp, val_pos)
            entry.b_brace -= text.count("}", bp, val_pos) - text.count("{", bp, val_pos)
            entry.bal_pos = val_pos
        stop = entry.run_start
        kp = entry.b_paren if entry.b_paren > 0 else 0
        if len(entry.run_pos_paren) > kp:
            cand = entry.run_pos_paren[kp] + 1
            if cand > stop:
                stop = cand
        kb = entry.b_brack if entry.b_brack > 0 else 0
        if len(entry.run_pos_brack) > kb:
            cand = entry.run_pos_brack[kb] + 1
            if cand > stop:
                stop = cand
        kc = entry.b_brace if entry.b_brace > 0 else 0
        if len(entry.run_pos_brace) > kc:
            cand = entry.run_pos_brace[kc] + 1
            if cand > stop:
                stop = cand
        return stop


class _OuterQuoteTracker:
    """Monotone outer-quote tracker for single- and triple-quoted contexts in O(N)."""

    __slots__ = (
        "_expr_resume",
        "_has_triple_quote",
        "_last_tq",
        "_matcher",
        "_quote_is_fstring",
        "_quote_line",
        "_quote_open",
        "_quote_pos",
        "_sq_is_fstring",
        "_sq_line",
        "_sq_open",
        "_sq_pos",
        "_text",
    )

    def __init__(self, text: str) -> None:
        self._text = text
        self._matcher = _BracketMatcher(text)
        has_dq3 = '"""' in text
        has_sq3 = "'''" in text
        self._has_triple_quote = has_dq3 or has_sq3
        self._last_tq: dict[str, int] | None = None
        if self._has_triple_quote:
            self._last_tq = {}
            if has_dq3:
                self._last_tq['"""'] = _find_last_unescaped_tq(text, '"""')
            if has_sq3:
                self._last_tq["'''"] = _find_last_unescaped_tq(text, "'''")
        self._quote_line = -1
        self._quote_pos = 0
        self._quote_open: str | None = None
        self._quote_is_fstring = False
        self._expr_resume: tuple[int, int, str, bool] | None = None
        self._sq_line = -1
        self._sq_pos = 0
        self._sq_open: str | None = None
        self._sq_is_fstring = False

    def advance(
        self, target: int, lstart: int, line_end: int
    ) -> tuple[str | None, str | None, bool]:
        if self._expr_resume is not None:
            r_line, r_pos, r_q, r_f = self._expr_resume
            if lstart != r_line:
                self._expr_resume = None
            elif target >= r_pos:
                self._quote_pos = r_pos
                self._quote_open = r_q
                self._quote_is_fstring = r_f
                self._expr_resume = None
        if not self._has_triple_quote and lstart != self._quote_line:
            self._quote_line = lstart
            self._quote_pos = lstart
            self._quote_open = None
            self._quote_is_fstring = False
        elif lstart != self._quote_line:
            self._quote_line = lstart
            if self._quote_open is not None and len(self._quote_open) == 1:
                self._quote_is_fstring = False
        self._quote_pos, self._quote_open, self._quote_is_fstring, resume = _advance_outer_quote(
            self._text,
            self._quote_pos,
            self._quote_open,
            target,
            cur_lstart=lstart,
            q_is_fstring=self._quote_is_fstring,
            last_tq=self._last_tq,
            line_end=line_end,
            matcher=self._matcher,
        )
        if resume is not None:
            self._expr_resume = (lstart, resume[0], resume[1], resume[2])
        if self._quote_open is not None and len(self._quote_open) == 3:
            outer_tq = self._quote_open
            if lstart != self._sq_line:
                self._sq_line = lstart
                self._sq_pos = lstart
                self._sq_open = None
                self._sq_is_fstring = False
            self._sq_pos, self._sq_open, self._sq_is_fstring, _ = _advance_outer_quote(
                self._text,
                self._sq_pos,
                self._sq_open,
                target,
                cur_lstart=lstart,
                q_is_fstring=self._sq_is_fstring,
                ignore_triple=True,
                line_end=line_end,
                matcher=self._matcher,
            )
            if self._sq_open is not None:
                return self._sq_open, outer_tq, self._sq_is_fstring
            return outer_tq, outer_tq, False
        return self._quote_open, None, self._quote_is_fstring

    def skip_to(self, end_pos: int, lstart: int) -> None:
        if self._expr_resume is not None:
            r_line, r_pos, r_q, r_f = self._expr_resume
            if lstart == r_line and end_pos >= r_pos:
                self._quote_pos = end_pos
                self._quote_open = r_q
                self._quote_is_fstring = r_f
                self._expr_resume = None
                return
        if end_pos > self._quote_pos:
            self._quote_pos = end_pos
        if self._sq_line == lstart and end_pos > self._sq_pos:
            self._sq_pos = end_pos

    def skip_benign_expr(
        self,
        line_rest: str,
        val_pos: int,
        le_header: int,
        lstart: int,
        outer_q: str | None,
        *,
        allow_same_quote: bool = False,
    ) -> None:
        if outer_q is None or len(outer_q) != 1 or outer_q not in line_rest:
            return
        benign_end = _rejected_expr_span_end(line_rest, outer_q, allow_same_quote=allow_same_quote)
        if benign_end > 0 and val_pos + benign_end <= le_header:
            self.skip_to(val_pos + benign_end, lstart)


def scrub_credential_assignments(
    text: str,
    *,
    preserve_unquoted_eq_key: bool = False,
    replacement: str = CREDENTIAL_TAG,
) -> tuple[str, int]:
    """Redact single-line and multiline credential assignments in strictly O(N) time."""
    if "=" not in text and ":" not in text:
        return text, 0
    state = _ScanState(text)
    parts: list[str] = []
    out_pos = 0
    pos = 0
    count = 0
    n = len(text)
    tok_cache = _UnquotedTokenCache(state)
    quote_tracker = _OuterQuoteTracker(text)
    matcher = _BracketMatcher(text)

    while pos < n:
        m = _ASSIGN_HEADER_RE.search(text, pos)
        if m is None:
            break
        pos = m.end()
        key_quote = m.group(2)
        key_name = m.group(3)
        op = m.group(4)
        kind = _classify_cred_name(key_name)
        if kind is None:
            continue

        lstart = state.line_start_at(m.start())
        val_pos = m.end()
        if val_pos >= n:
            continue

        le_header = state.line_end_at(val_pos)
        base_diff, base_indent, _ = state.line_indent(lstart)
        if not key_quote and op == ":":
            p_after = val_pos
            while p_after < le_header and text[p_after] in " \t\r":
                p_after += 1
            if p_after >= le_header or text[p_after] == "#" or text.startswith("//", p_after):
                is_cf_header = state.line_first_word(lstart) in _LINE_CONTROL_FLOW_KEYWORDS
                if not is_cf_header:
                    before_key = text[max(lstart, m.start() - 80) : m.start()]
                    kw_m = _PRECEDING_KEYWORD_RE.search(before_key)
                    is_cf_header = (
                        kw_m is not None and kw_m.group(1).lower() in _CONTROL_FLOW_KEYWORDS
                    )
                if is_cf_header:
                    if p_after < le_header:
                        continue
                    nxt = state.skip_blank_lines(le_header + 1) if le_header < n else n
                    if nxt >= n:
                        continue
                    _, _, nxt_start = state.line_indent(nxt)
                    nxt_le = state.line_end_at(nxt)
                    if _next_line_secret_end(text, nxt_start, nxt_le, kind, key_name) < 0:
                        continue

        typed_eq_end = -1
        if op == ":" and not key_quote:
            typed_after = _match_typed_assign_eq(text, val_pos, le_header)
            if typed_after >= 0:
                val_pos = typed_after
                typed_eq_end = val_pos
                op = "="
                if val_pos >= n:
                    continue

        if _is_already_redacted_value(text[val_pos : min(n, val_pos + 24)]):
            continue

        if text[val_pos] == "\\":
            b = val_pos + 1
            while b < n and text[b] in " \t":
                b += 1
            if b < n and text[b] == "\r":
                b += 1
            if b < n and text[b] == "\n":
                nxt = b + 1
                if nxt < n and text[nxt] in "+-" and not text.startswith(("+++", "---"), nxt):
                    nxt += 1
                while nxt < n and text[nxt] in " \t":
                    nxt += 1
                val_pos = nxt
                if val_pos >= n or _is_already_redacted_value(text[val_pos : min(n, val_pos + 24)]):
                    continue

        le = state.line_end_at(val_pos)
        val_end = -1
        value_was_quoted = False
        val_quote = '"'
        outer_q: str | None = None
        outer_tq: str | None = None
        outer_is_fstring = False
        outer_limit: int | None = None
        scanned_outer_quote = False

        p_blank = val_pos
        while p_blank < le and text[p_blank] in " \t\r":
            p_blank += 1
        if p_blank == le:
            block_end = _consume_indented_block_value(
                state, le, base_diff, base_indent, kind=kind, key_name=key_name
            )
            if block_end > val_pos:
                val_end = block_end
        elif (
            op == ":" and text[val_pos] in "|>" and _is_yaml_block_scalar_header(text, val_pos, le)
        ):
            block_end = _consume_yaml_block_scalar(state, le, base_diff, base_indent)
            if block_end > le:
                val_end = block_end
        else:
            if val_pos < le_header:
                outer_q, outer_tq, outer_is_fstring = quote_tracker.advance(
                    m.start(), lstart, le_header
                )
                scanned_outer_quote = True
                if outer_q is not None and len(outer_q) == 1:
                    close_outer = tok_cache.next_unescaped_quote(outer_q, val_pos, lstart, le)
                    if close_outer >= 0:
                        outer_limit = close_outer
            if outer_limit == val_pos:
                if val_pos + 1 >= le or (
                    text[val_pos + 1] in _OUTER_QUOTE_AFTER
                    and (
                        outer_q is None
                        or (not key_quote and m.start() > lstart and text[m.start() - 1] == outer_q)
                        or not tok_cache.is_inverted_delimiter_secret_open(
                            outer_q, val_pos, lstart, le
                        )
                    )
                ):
                    continue
                outer_q = outer_tq
                outer_is_fstring = False
                outer_limit = None
            if text[val_pos] == "(":
                paren_end = _consume_parenthesized_strings(state, val_pos, limit=outer_limit)
                if paren_end > val_pos:
                    val_end = paren_end
            if val_end < 0:
                q_bound = outer_limit if outer_limit is not None else le
                str_p = val_pos
                pref_m = _STR_PREFIX_RE.match(text, str_p)
                if pref_m is not None:
                    str_p = pref_m.end()
                if str_p < q_bound and text[str_p] in ('"', "'", "`"):
                    qch = text[str_p]
                    q = qch * 3 if qch in ('"', "'") and text.startswith(qch * 3, str_p) else qch
                    val_quote = q
                    q_body_start = str_p + len(q)
                    close_same = _find_same_line_close(text, q_body_start, q_bound, q)
                    if close_same >= 0:
                        inner = text[q_body_start:close_same]
                        after_q = close_same + len(q)
                        ext = state.extend_quoted_concat(
                            after_q, q, keep_closing_quote=False, limit=outer_limit
                        )
                        if (
                            len(q) == 1
                            and ext < q_bound
                            and text[ext] not in _OUTER_QUOTE_AFTER
                            and text[ext] != q
                        ):
                            ext = tok_cache.trimmed_token_end(
                                ext, lstart, q_bound, op, outer_q, outer_tq
                            )
                        has_multiline = ext > after_q
                        if not inner and not has_multiline:
                            if not (kind == "exact_pw_secret" and op == "=" and typed_eq_end < 0):
                                continue
                        elif (
                            (
                                kind == "token"
                                and not has_multiline
                                and not inner.isdigit()
                                and len(inner) < 6
                            )
                            or (kind == "token" and not has_multiline and len(inner) < 4)
                            or (_is_already_redacted_value(inner) and not has_multiline)
                            or (not has_multiline and _is_shell_pwd_path(key_name, inner))
                        ):
                            continue
                        val_end = ext
                        value_was_quoted = True
                    elif outer_limit is not None:
                        val_end = outer_limit
                    else:
                        close_later = state.find_closing_quote(q, le)
                        if close_later >= 0:
                            val_end = state.extend_quoted_concat(
                                close_later + len(q), q, keep_closing_quote=False
                            )
                            value_was_quoted = True
                        else:
                            end_line = le - 1 if le > val_pos and text[le - 1] == "\r" else le
                            val_end = state.extend_unquoted_continuations(
                                end_line,
                                base_diff,
                                base_indent,
                                allow_indented=True,
                                allow_dense_tail=True,
                            )
                else:
                    trimmed_end = tok_cache.trimmed_token_end(
                        val_pos, lstart, le, op, outer_q, outer_tq
                    )
                    if outer_limit is not None and trimmed_end > outer_limit:
                        trimmed_end = outer_limit
                    line_rest = text[val_pos : min(le, val_pos + 256)]
                    allow_same_q = _allow_same_type_nested_quote(
                        line_rest, outer_q, outer_is_fstring
                    )
                    if _is_non_secret_unquoted_span(
                        state,
                        val_pos,
                        trimmed_end,
                        kind,
                        op,
                        line_rest,
                        outer_q=outer_q,
                        allow_same_quote=allow_same_q,
                    ) or (
                        key_name.lower() == "pwd"
                        and trimmed_end - val_pos <= 512
                        and _is_shell_pwd_path(key_name, text[val_pos:trimmed_end])
                    ):
                        if scanned_outer_quote:
                            quote_tracker.skip_benign_expr(
                                line_rest,
                                val_pos,
                                le_header,
                                lstart,
                                outer_q,
                                allow_same_quote=allow_same_q,
                            )
                        continue
                    scanned_expr_end = _scan_secret_expr_token_end(
                        state,
                        val_pos,
                        le,
                        op,
                        outer_q,
                        outer_tq,
                        outer_is_fstring=outer_is_fstring,
                        matcher=matcher,
                        outer_limit=outer_limit,
                    )
                    if scanned_expr_end > trimmed_end and (
                        allow_same_q or outer_limit is None or scanned_expr_end <= outer_limit
                    ):
                        val_end = scanned_expr_end
                        if outer_limit is None and not (outer_q is not None and len(outer_q) == 1):
                            val_end = state.extend_unquoted_continuations(
                                val_end,
                                base_diff,
                                base_indent,
                                allow_indented=True,
                            )
                    else:
                        expr_end = _rejected_expr_span_end(
                            line_rest, outer_q, allow_same_quote=allow_same_q
                        )
                        if expr_end > 0 and val_pos + expr_end > trimmed_end:
                            cand_end = val_pos + expr_end
                            if allow_same_q or outer_limit is None or cand_end <= outer_limit:
                                trimmed_end = cand_end
                        if outer_limit is not None:
                            val_end = trimmed_end
                        else:
                            val_end = state.extend_unquoted_continuations(
                                trimmed_end,
                                base_diff,
                                base_indent,
                                allow_indented=True,
                            )

        if val_end <= val_pos:
            continue

        if key_quote and op == ":":
            rep_start = m.end()
            if value_was_quoted:
                rep_q = val_quote if (outer_q == '"' and '"' not in val_quote) else '"'
                rep = f"{rep_q}{replacement}{rep_q}"
            else:
                rep = replacement
        elif typed_eq_end >= 0:
            rep_start = typed_eq_end
            if value_was_quoted:
                rep_q = val_quote if (outer_q == '"' and '"' not in val_quote) else '"'
                rep = f"{rep_q}{replacement}{rep_q}"
            else:
                rep = replacement
        elif op == ":" or preserve_unquoted_eq_key:
            rep_start = m.end()
            rep = replacement
        else:
            rep_start = m.start()
            rep = replacement

        parts.append(text[out_pos:rep_start])
        parts.append(rep)
        out_pos = val_end
        pos = val_end
        if scanned_outer_quote and val_end <= le_header:
            quote_tracker.skip_to(val_end, lstart)
        count += 1

    if count:
        parts.append(text[out_pos:])
        current = "".join(parts)
    else:
        current = text

    if "getenv(" in current or "environ.get(" in current:
        current, env_count = _scrub_env_defaults(current, replacement)
        count += env_count

    return current, count


def _scrub_env_defaults(text: str, replacement: str) -> tuple[str, int]:
    state = _ScanState(text)
    parts: list[str] = []
    out_pos = 0
    pos = 0
    count = 0
    n = len(text)
    while pos < n:
        m = _ENV_DEFAULT_RE.search(text, pos)
        if m is None:
            break
        pos = m.end()
        if _classify_cred_name(m.group(1)) is None:
            continue
        qch = m.group(2)
        q_start = m.start(2)
        q = qch * 3 if text.startswith(qch * 3, q_start) else qch
        body_start = q_start + len(q)
        le = state.line_end_at(body_start)
        close_same = _find_same_line_close(text, body_start, le, q)
        if close_same >= 0:
            inner = text[body_start:close_same]
            after_q = close_same + len(q)
            ext = state.extend_quoted_concat(after_q, q, keep_closing_quote=True)
            has_multiline = ext > close_same
            if _is_already_redacted_value(inner) and not has_multiline:
                continue
            if not has_multiline and (len(inner) < 6 or _is_shell_pwd_path(m.group(1), inner)):
                continue
            rep_end = ext
            next_pos = ext + len(q)
        else:
            close_later = state.find_closing_quote(q, le)
            if close_later < 0:
                continue
            rep_end = state.extend_quoted_concat(close_later + len(q), q, keep_closing_quote=True)
            next_pos = rep_end + len(q)
        parts.append(text[out_pos:body_start])
        parts.append(replacement)
        out_pos = rep_end
        pos = next_pos
        count += 1
    if count == 0:
        return text, 0
    parts.append(text[out_pos:])
    return "".join(parts), count


# ------------------------------------------------------------------ JSON-first leaf scrubbing

_FULL_REDACTION_TAG_RE: Final[re.Pattern[str]] = re.compile(r"^\[REDACTED(?::[A-Za-z0-9_]+)?\]$")
_JSON_AUTH_SCHEME_VAL_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:Basic|Token|ApiKey|Api-Key|Digest|OAuth|AWS4-HMAC-SHA256|Negotiate|NTLM|Bearer)"
    r"\s+(\S.*)",
    re.IGNORECASE | re.DOTALL,
)
# Legal unescaped in RFC 8259 strings, but treated as line breaks by JS and `str.splitlines`.
_JSON_LINE_SEP_ESCAPES: Final[dict[int, str]] = {
    0x85: "\\u0085",
    0x2028: "\\u2028",
    0x2029: "\\u2029",
}


class _JsonRawNum:
    """Wrapper preserving exact JSON numeric lexemes without float overflow or precision loss."""

    __slots__ = ("raw",)

    def __init__(self, raw: str) -> None:
        self.raw = raw


class _JsonRawToken:
    """Internal delimiter token for iterative JSON serialization."""

    __slots__ = ("raw",)

    def __init__(self, raw: str) -> None:
        self.raw = raw


_TOK_RBRACK: Final[_JsonRawToken] = _JsonRawToken("]")
_TOK_RBRACE: Final[_JsonRawToken] = _JsonRawToken("}")
_TOK_COMMA: Final[_JsonRawToken] = _JsonRawToken(", ")
_TOK_COLON: Final[_JsonRawToken] = _JsonRawToken(": ")


class _JsonObj:
    """Wrapper preserving JSON object key order and duplicate keys."""

    __slots__ = ("pairs",)

    def __init__(self, pairs: list[tuple[str, _JsonNode]]) -> None:
        self.pairs = pairs


type _JsonNode = bool | str | _JsonRawNum | _JsonObj | list[_JsonNode] | None


def _reject_json_constant(token: str) -> NoReturn:
    raise ValueError(f"non-RFC-8259 JSON constant: {token}")


def _trimmed_bounds(text: str) -> tuple[int, int]:
    """Return ``(first_non_ws, last_non_ws)`` without copying ``text`` (``i > j`` if blank)."""
    n = len(text)
    i = 0
    while i < n and text[i] in " \t\r\n":
        i += 1
    j = n - 1
    while j >= i and text[j] in " \t\r\n":
        j -= 1
    return i, j


def _parse_strict_json_value(text: str, *, allow_string: bool) -> tuple[_JsonNode, int, int] | None:
    """Parse strict RFC 8259 JSON object/array (and optionally string), preserving numbers/keys."""
    i, j = _trimmed_bounds(text)
    if i > j:
        return None
    first, last = text[i], text[j]
    is_container = (first == "{" and last == "}") or (first == "[" and last == "]")
    is_string = allow_string and first == '"' and last == '"' and j > i
    if not (is_container or is_string):
        return None
    try:
        parsed: _JsonNode = json.loads(
            text,
            object_pairs_hook=_JsonObj,
            parse_float=_JsonRawNum,
            parse_int=_JsonRawNum,
            parse_constant=_reject_json_constant,
        )
    except (json.JSONDecodeError, ValueError, RecursionError):
        return None
    if not isinstance(parsed, (_JsonObj, list, str)):
        return None
    return parsed, i, j


def _dump_json_str(value: str) -> str:
    """Serialize ``value`` as a valid RFC 8259 JSON string safe for UTF-8 encoding."""
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        return json.dumps(value, ensure_ascii=True)
    return json.dumps(value, ensure_ascii=False).translate(_JSON_LINE_SEP_ESCAPES)


def _serialize_json_node(root: _JsonNode) -> str:
    """Iteratively serialize a ``_JsonNode`` to valid RFC 8259 JSON in O(N)."""
    out: list[str] = []
    stack: list[_JsonNode | _JsonRawToken] = [root]
    while stack:
        item = stack.pop()
        if isinstance(item, _JsonRawToken):
            out.append(item.raw)
        elif item is None:
            out.append("null")
        elif isinstance(item, bool):
            out.append("true" if item else "false")
        elif isinstance(item, str):
            out.append(_dump_json_str(item))
        elif isinstance(item, _JsonRawNum):
            out.append(item.raw)
        elif isinstance(item, list):
            out.append("[")
            stack.append(_TOK_RBRACK)
            for idx in range(len(item) - 1, -1, -1):
                stack.append(item[idx])
                if idx > 0:
                    stack.append(_TOK_COMMA)
        else:
            pairs = item.pairs
            out.append("{")
            stack.append(_TOK_RBRACE)
            for idx in range(len(pairs) - 1, -1, -1):
                k, v = pairs[idx]
                stack.append(v)
                stack.append(_TOK_COLON)
                stack.append(k)
                if idx > 0:
                    stack.append(_TOK_COMMA)
    return "".join(out)


type _JsonKeyCtx = tuple[str, str]


def _json_key_context(key: str, inherited: _JsonKeyCtx | None) -> _JsonKeyCtx | None:
    """Return the ``(key, kind)`` governing values under ``key``, or ``None`` if not sensitive.

    An enclosing credential key wins, so everything nested below it stays redacted.
    """
    if inherited is not None and inherited[1] != "authorization":
        return inherited
    kind = _classify_cred_name(key)
    if kind is not None:
        return key, kind
    if key.lower() == "authorization":
        return key, "authorization"
    return inherited


def _scrub_json_auth_value(val: str, scrubbed: str, count: int) -> tuple[str, int]:
    """Redact a whole ``<scheme> <credentials>`` value unless its credentials are already a tag."""
    orig_m = _JSON_AUTH_SCHEME_VAL_RE.fullmatch(val.strip())
    if orig_m is None or len(orig_m.group(1)) < 4:
        return scrubbed, count
    new_m = _JSON_AUTH_SCHEME_VAL_RE.fullmatch(scrubbed.strip())
    if new_m is not None and _FULL_REDACTION_TAG_RE.fullmatch(new_m.group(1)) is not None:
        return scrubbed, count
    return CREDENTIAL_TAG, max(count, 1)


def _scrub_json_scalar(
    ctx: _JsonKeyCtx | None,
    val: bool | str | _JsonRawNum | None,
    scrub_leaf: Callable[[str], tuple[str, int]],
    *,
    cred_replacement: str,
    extra_secrets: Sequence[str],
) -> tuple[bool | str | _JsonRawNum | None, int]:
    """Scrub a scalar JSON value with full awareness of its governing object key."""
    if val is None or isinstance(val, bool):
        return val, 0
    if isinstance(val, _JsonRawNum):
        if extra_secrets:
            s_num, nc = scrub_extra_secrets(val.raw, extra_secrets)
            if nc:
                return s_num, nc
        if ctx is None or ctx[1] == "authorization":
            return val, 0
        min_len = 6 if ctx[1] == "token" else 4
        if len(val.raw) >= min_len or (ctx[1] == "exact_pw_secret" and not val.raw.isdigit()):
            return cred_replacement, 1
        return val, 0

    # `val` is a `str`.
    scrubbed, vc = scrub_leaf(val)
    if ctx is None or not val or _FULL_REDACTION_TAG_RE.match(scrubbed.strip()) is not None:
        return scrubbed, vc
    key, kind = ctx
    if kind == "authorization":
        return _scrub_json_auth_value(val, scrubbed, vc)
    if _is_shell_pwd_path(key, val):
        return scrubbed, vc
    if (
        kind == "token"
        and "\n" not in val
        and ((not val.isdigit() and len(val) < 6) or len(val) < 4)
    ):
        return scrubbed, vc
    return cred_replacement, max(vc, 1)


def _scrub_json_tree(
    root: _JsonNode,
    scrub_leaf: Callable[[str], tuple[str, int]],
    *,
    cred_replacement: str,
    extra_secrets: Sequence[str],
) -> tuple[_JsonNode, int]:
    """Iteratively scrub every scalar leaf in a JSON tree, honoring enclosing credential keys."""
    if isinstance(root, str):
        return scrub_leaf(root)
    if not isinstance(root, (_JsonObj, list)):
        return root, 0
    total = 0
    stack: list[tuple[_JsonObj | list[_JsonNode], _JsonKeyCtx | None]] = [(root, None)]
    while stack:
        cur, inherited = stack.pop()
        if isinstance(cur, _JsonObj):
            pairs = cur.pairs
            for idx, (key, val) in enumerate(pairs):
                s_key, kc = scrub_leaf(key)
                total += kc
                ctx = _json_key_context(key, inherited)
                if isinstance(val, (_JsonObj, list)):
                    pairs[idx] = (s_key, val)
                    stack.append((val, ctx))
                    continue
                s_val, vc = _scrub_json_scalar(
                    ctx,
                    val,
                    scrub_leaf,
                    cred_replacement=cred_replacement,
                    extra_secrets=extra_secrets,
                )
                total += vc
                pairs[idx] = (s_key, s_val)
        else:
            for idx, item in enumerate(cur):
                if isinstance(item, (_JsonObj, list)):
                    stack.append((item, inherited))
                    continue
                s_item, ic = _scrub_json_scalar(
                    inherited,
                    item,
                    scrub_leaf,
                    cred_replacement=cred_replacement,
                    extra_secrets=extra_secrets,
                )
                total += ic
                cur[idx] = s_item
    return root, total


def scrub_json_text(
    text: str,
    scrub_leaf: Callable[[str], tuple[str, int]],
    *,
    cred_replacement: str = CREDENTIAL_TAG,
    extra_secrets: Sequence[str] = (),
) -> tuple[str, int] | None:
    """Scrub valid RFC 8259 JSON (object/array/string) or JSONL leaf-by-leaf in O(N).

    Returns ``None`` if ``text`` is neither a valid JSON document nor valid
    JSONL (every non-empty line is a JSON object or array), signaling the caller
    to use the raw multiline text scrubber. When zero redactions occur, returns
    ``(text, 0)`` verbatim without reformatting.
    """
    i, j = _trimmed_bounds(text)
    if i > j:
        return None
    first, last = text[i], text[j]
    if first not in '{["' or last not in '}]"':
        return None

    parsed_doc = _parse_strict_json_value(text, allow_string=True)
    if parsed_doc is not None:
        root, lead_end, trail_start = parsed_doc
        scrubbed_root, count = _scrub_json_tree(
            root,
            scrub_leaf,
            cred_replacement=cred_replacement,
            extra_secrets=extra_secrets,
        )
        if count == 0:
            return text, 0
        serialized = _serialize_json_node(scrubbed_root)
        return f"{text[:lead_end]}{serialized}{text[trail_start + 1 :]}", count

    # JSONL fallback: only when every non-empty line is a valid JSON object/array.
    if first not in "{[" or last not in "}]" or "\n" not in text:
        return None
    # Split on "\n" only: `str.splitlines` also breaks on U+2028 etc., legal inside strings.
    lines = [f"{line}\n" for line in text.split("\n")]
    lines[-1] = lines[-1][:-1]
    line_bounds: list[tuple[int, int] | None] = []
    non_empty = 0
    for line in lines:
        li, lj = _trimmed_bounds(line)
        if li > lj:
            line_bounds.append(None)
            continue
        lf, ll = line[li], line[lj]
        if not ((lf == "{" and ll == "}") or (lf == "[" and ll == "]")):
            return None
        line_bounds.append((li, lj))
        non_empty += 1
    if non_empty < 2:
        return None

    parsed_lines: list[tuple[int, int, _JsonNode] | None] = []
    for line, bounds in zip(lines, line_bounds, strict=True):
        if bounds is None:
            parsed_lines.append(None)
            continue
        parsed_line = _parse_strict_json_value(line, allow_string=False)
        if parsed_line is None:
            return None
        node, li, lj = parsed_line
        parsed_lines.append((li, lj, node))

    out_lines: list[str] = []
    total_count = 0
    for line, entry in zip(lines, parsed_lines, strict=True):
        if entry is None:
            out_lines.append(line)
            continue
        li, lj, node = entry
        scrubbed_node, line_count = _scrub_json_tree(
            node,
            scrub_leaf,
            cred_replacement=cred_replacement,
            extra_secrets=extra_secrets,
        )
        if line_count == 0:
            out_lines.append(line)
        else:
            total_count += line_count
            serialized = _serialize_json_node(scrubbed_node)
            out_lines.append(f"{line[:li]}{serialized}{line[lj + 1 :]}")
    if total_count == 0:
        return text, 0
    return "".join(out_lines), total_count
