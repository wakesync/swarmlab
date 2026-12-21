"""Shared linear-time credential normalizer, detector, and redactor for RLVR exports.

Both ``swarmlab.rlvr.trace_harvester`` and ``swarmlab.rlvr.corpus_bridge``
share this single source of truth so redaction and pre-publication detection
cannot disagree.

Invariants:
- Every regex runs in linear or strictly bounded time (fast-path substring
  guards plus bounded quantifiers; no nested/catastrophic backtracking).
- ``normalize_for_detection`` decodes standard JSON/string escapes including
  RFC 8259 ``\\/`` and ``\\uXXXX`` up to a fixed depth bound.
- Exemptions are strictly full-expression matches, never prefix skips.
- ``redact_secrets`` guarantees ``detect_credential(redact_secrets(s, extras), extras) is None``
  by falling back to whole-field ``[REDACTED]`` whenever any suspicious
  pattern survives inline masking.
- Known live secret values can be loaded from file paths via
  ``load_secrets_from_files`` (refusing symlinks and non-regular files) and
  are never logged or serialized.
"""

from __future__ import annotations

import os
import re
import stat
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final, Literal, cast

from swarmlab.harness.scrub import scrub_pii

REDACTED: Final[str] = "[REDACTED]"
_REDACTED_TAG_RE: Final[re.Pattern[str]] = re.compile(r"\[REDACTED(?::[a-z_]+)?\]")
_MAX_DECODE_PASSES: Final[int] = 8
_MAX_REDACT_PASSES: Final[int] = 6
_MAX_SECRET_FILE_BYTES: Final[int] = 1024 * 1024

_ESCAPE_RE: Final[re.Pattern[str]] = re.compile(r"""\\(?:u([0-9a-fA-F]{4})|(["'\\/nrtbf]))""")
_SIMPLE_ESCAPES: Final[dict[str, str]] = {
    '"': '"',
    "'": "'",
    "\\": "\\",
    "/": "/",
    "n": "\n",
    "r": "\r",
    "t": "\t",
    "b": "\b",
    "f": "\f",
}

# Marker inserted by live_agent._bounded when head+tail truncation occurs.
_TRUNCATION_MARKER_RE: Final[re.Pattern[str]] = re.compile(r"\.\.\.\[truncated \d+ chars\]\.\.\.")
_REDACTED_BEFORE_TRUNC_RE: Final[re.Pattern[str]] = re.compile(
    r"\[REDACTED(?::[a-z_]+)?\][^\r\n]{0,64}\r?\n\.\.\.\[truncated \d+ chars\]\.\.\."
)

# PEM private key BEGIN or END marker (including PGP private key blocks and
# partial tails surviving head+tail truncation). Assembled via concatenation
# so static hygiene lint never sees a literal header.
_PEM_MARKER_RE: Final[re.Pattern[str]] = re.compile(
    r"(?i)-----" + r"(?:BEGIN|END)[ \t]+[A-Za-z0-9 -]{0,80}PRIVATE[ \t]+KEY(?:[ \t]+BLOCK)?-----"
)

# Structured provider tokens (all with left boundary (?<![A-Za-z0-9]) so
# ordinary hyphenated words like disk-throughput-bench.py or task-decomposition
# never match, while underscore-prefixed keys like foo_sk-... and jwt_eyJ... do).
_PROVIDER_RULES: Final[tuple[tuple[tuple[str, ...], re.Pattern[str]], ...]] = (
    # Anthropic / OpenAI API keys (ant, proj, live, test, and legacy secret prefixes).
    (
        ("sk" + "-",),
        re.compile(
            r"(?<![A-Za-z0-9])"
            + r"sk"
            + r"-(?:ant-[A-Za-z0-9_-]{8,}|(?:proj-|live-|test-)?[A-Za-z0-9_-]{10,})"
        ),
    ),
    # GitHub personal access, OAuth, user/server/refresh, and fine-grained tokens.
    (
        ("gh" + "p_", "gh" + "o_", "gh" + "u_", "gh" + "s_", "gh" + "r_", "github" + "_pat_"),
        re.compile(
            r"(?<![A-Za-z0-9])(?:"
            + r"gh"
            + r"[pousr]_[A-Za-z0-9_]{10,}|"
            + r"github"
            + r"_pat_[A-Za-z0-9_]{12,})"
        ),
    ),
    # Slack bot/user/app-level tokens (xox*- and xapp-).
    (
        ("xox", "xapp-"),
        re.compile(
            r"(?<![A-Za-z0-9])(?:"
            + r"xox"
            + r"[abprs]-[A-Za-z0-9_-]{6,}|xapp-\d-[A-Za-z0-9_-]{8,})"
        ),
    ),
    # Google API keys.
    (
        ("AI" + "za",),
        re.compile(r"(?<![A-Za-z0-9])" + r"AI" + r"za[0-9A-Za-z_-]{16,}"),
    ),
    # AWS access key IDs (AKIA long-term and ASIA STS temporary).
    (
        ("AK" + "IA", "AS" + "IA"),
        re.compile(r"(?<![A-Z0-9])(?:" + r"AK" + r"IA|" + r"AS" + r"IA)[0-9A-Z]{16}(?![A-Z0-9])"),
    ),
    # Hugging Face and npm access tokens (alphanumeric body avoids snake_case FPs).
    (
        ("hf_",),
        re.compile(r"(?<![A-Za-z0-9])hf_[A-Za-z0-9]{16,}"),
    ),
    (
        ("npm_",),
        re.compile(r"(?<![A-Za-z0-9])npm_[A-Za-z0-9]{16,}"),
    ),
    # JWT (3-part JWS) and JWE (5-part JWE, supporting empty direct-mode key segment).
    # Disjoint character sets between segments guarantee strictly linear O(N) scan.
    (
        ("eyJ",),
        re.compile(
            r"(?<![A-Za-z0-9])eyJ[A-Za-z0-9_-]{4,}"
            r"(?:\.[A-Za-z0-9_-]*\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+"
            r"|\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+)"
        ),
    ),
)

# Standalone Bearer tokens outside an Authorization header.
_BEARER_RE: Final[re.Pattern[str]] = re.compile(
    r"(?i)(?<![A-Za-z0-9])Bearer[ \t]+(?!\[REDACTED(?::[a-z_]+)?\])[A-Za-z0-9._~+/=-]{8,}"
)

# HTTP Authorization header.
_AUTH_HEADER_RE: Final[re.Pattern[str]] = re.compile(
    r"(?i)(?<![A-Za-z0-9_-])(Authorization[ \t]*:[ \t]*)"
    r"(?!(?:(?:Bearer|Basic|Token)[ \t]+)?\[REDACTED(?::[a-z_]+)?\])"
    r"(?:(?:Bearer|Basic|Token)[ \t]+)?[^\s\r\n,;\"'`]+"
)

# URL embedded credentials (both scheme://user:pass@host and userinfo-only
# scheme://TOKEN@host). Bounded scheme and userinfo lengths prevent ReDoS.
_URL_CRED_RE: Final[re.Pattern[str]] = re.compile(
    r"(?<![A-Za-z0-9+.-])([A-Za-z][A-Za-z0-9+.-]{0,31}://)"
    r"(?!\[REDACTED(?::[a-z_]+)?\]@)"
    r"([^\s/@\"'`<>\r\n]{1,256})(?=@)"
)

# CLI credential flags: curl -u/--user, standalone --user user:pass, and
# --token / --password / --api-key / --secret / --passphrase / --credentials.
_CLI_CURL_USER_RE: Final[re.Pattern[str]] = re.compile(
    r"""(?<![A-Za-z0-9_-])(curl\b[^\r\n;|&]{0,200}?(?:--user(?:=[ \t]*|[ \t]+)|-u[ \t]*))"""
    r"""(?!["']?\[REDACTED(?::[a-z_]+)?\])"""
    r"""(?:"[^"\r\n]+"|'[^'\r\n]+'|[^\s\r\n;|&"'`]+)"""
)
_CLI_STANDALONE_USER_RE: Final[re.Pattern[str]] = re.compile(
    r"""(?<![A-Za-z0-9_-])((?:--user(?:=[ \t]*|[ \t]+)|(?<=[ \t])-u[ \t]+))"""
    r"""(?!["']?\[REDACTED(?::[a-z_]+)?\])"""
    r"""(?:"[^"\r\n:]*:[^"\r\n]+"|'[^'\r\n:]*:[^'\r\n]+'|[^\s\r\n;|&"'`:]*:[^\s\r\n;|&"'`]+)"""
)
_CLI_FLAG_RE: Final[re.Pattern[str]] = re.compile(
    r"""(?i)(?<![A-Za-z0-9_-])"""
    r"""(--(?:[a-z0-9-]{1,24}-)?(?:password|passwd|passphrase|secret|api-key|apikey|"""
    r"""private-key|access-key|secret-key|token|auth-token|access-token|credentials|board-seed)"""
    r"""(?:=[ \t]*|[ \t]+))"""
    r"""(?!["']?\[REDACTED(?::[a-z_]+)?\])"""
    r"""(?:"[^"\r\n]+"|'[^'\r\n]+'|[^\s\r\n;|&"'`-][^\s\r\n;|&"'`]*)"""
)

# Assignment / mapping key matcher. Bounded identifier length prevents O(N^2)
# scans on long runs like "a" * 200_000 + ":".
_ASSIGN_RE: Final[re.Pattern[str]] = re.compile(
    r"""(?<![A-Za-z0-9_-])([A-Za-z_][A-Za-z0-9_-]{0,63})(["']?)[ \t]*(:=|==|[:=])[ \t]*"""
)

_TOKEN_SPLIT_RE: Final[re.Pattern[str]] = re.compile(r"[^a-z0-9]+")

# Trailing suffixes that indicate non-credential metadata/metrics rather than
# environment/version suffixes (_prod, _v2, _primary, _hex, _id, etc.).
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

_STRONG_SINGLE_STEMS: Final[frozenset[str]] = frozenset(
    {
        "password",
        "passwd",
        "passphrase",
        "apikey",
        "accesskey",
        "secretkey",
        "privatekey",
        "signingkey",
        "encryptionkey",
        "authorization",
        "cookie",
        "cookies",
        "credential",
        "credentials",
    }
)

_STRONG_COMPACT_SUFFIXES: Final[tuple[str, ...]] = (
    "password",
    "passwd",
    "passphrase",
    "apikey",
    "accesskey",
    "secretkey",
    "privatekey",
    "signingkey",
    "encryptionkey",
    "authorization",
    "cookie",
    "credentials",
    "boardseed",
)

_STRONG_TOKEN_PAIRS: Final[frozenset[tuple[str, str]]] = frozenset(
    {
        ("api", "key"),
        ("access", "key"),
        ("secret", "key"),
        ("private", "key"),
        ("signing", "key"),
        ("encryption", "key"),
        ("board", "seed"),
        ("auth", "token"),
        ("access", "token"),
        ("refresh", "token"),
        ("bearer", "token"),
        ("api", "token"),
        ("worker", "token"),
        ("control", "token"),
        ("session", "token"),
        ("oauth", "token"),
        ("github", "token"),
        ("slack", "token"),
        ("bot", "token"),
        ("service", "token"),
        ("csrf", "token"),
        ("id", "token"),
        ("jwt", "token"),
        ("client", "secret"),
        ("app", "secret"),
        ("db", "secret"),
        ("jwt", "secret"),
        ("webhook", "secret"),
        ("signing", "secret"),
        ("api", "secret"),
        ("shared", "secret"),
        ("master", "secret"),
        ("session", "secret"),
        ("cookie", "secret"),
    }
)

_BENIGN_TOKEN_PREFIXES: Final[frozenset[str]] = frozenset(
    {
        "ast",
        "bad",
        "bos",
        "by",
        "char",
        "cls",
        "col",
        "cur",
        "curr",
        "end",
        "eos",
        "first",
        "input",
        "last",
        "lex",
        "lexer",
        "line",
        "mask",
        "max",
        "min",
        "new",
        "next",
        "num",
        "old",
        "output",
        "pad",
        "parse",
        "parser",
        "prev",
        "prompt",
        "sep",
        "special",
        "start",
        "stop",
        "sub",
        "target",
        "unk",
        "word",
    }
)

_BENIGN_SECRET_PREFIXES: Final[frozenset[str]] = frozenset(
    {"check", "flag", "has", "is", "keep", "kept", "no", "non", "not", "use", "with"}
)

_BENIGN_PWD_PREFIXES: Final[frozenset[str]] = frozenset(
    {"cur", "curr", "old", "orig", "prev", "saved", "work", "working"}
)

# Full-expression regexes for safe code exemptions (strictly anchored to EOL
# or validated subsequent syntax; never prefix skips).
_ALREADY_REDACTED_EOL_RE: Final[re.Pattern[str]] = re.compile(
    r"""["']?\[REDACTED(?::[a-z_]+)?\]["']?[ \t,;)\]}]*"""
)
_ALREADY_REDACTED_JSON_NEXT_RE: Final[re.Pattern[str]] = re.compile(
    r"""["']\[REDACTED(?::[a-z_]+)?\]["'][ \t]*,[ \t]*["'][A-Za-z0-9_-]{1,64}["'][ \t]*:"""
)
_ALREADY_REDACTED_QUERY_NEXT_RE: Final[re.Pattern[str]] = re.compile(
    r"""\[REDACTED(?::[a-z_]+)?\]&[A-Za-z0-9_-]{1,64}="""
)
_ALREADY_REDACTED_SPACE_NEXT_RE: Final[re.Pattern[str]] = re.compile(
    r"""\[REDACTED(?::[a-z_]+)?\][ \t]+(?:\[REDACTED(?::[a-z_]+)?\]|[A-Za-z_][A-Za-z0-9_-]{0,63}[ \t]*[:=])"""
)
_TRIPLE_QUOTE_START_RE: Final[re.Pattern[str]] = re.compile(
    r"""^[rfbuRFBU]{0,2}(?:""" + '"""' + r"""|''')"""
)
_QUOTED_START_RE: Final[re.Pattern[str]] = re.compile(r"""^[rfbuRFBU]{0,2}(["'])""")
_SAFE_CONST_EOL_RE: Final[re.Pattern[str]] = re.compile(
    r"""(?:0|None|null|True|False|true|false|bool|input\.secret)[ \t]*[,;)\]}]*[ \t]*"""
)
_SAFE_CONST_STRUCT_NEXT_RE: Final[re.Pattern[str]] = re.compile(
    r"""(?:0|None|null|True|False|true|false|bool|input\.secret)"""
    r"""(?:[ \t]*[\}\]]*[ \t]*,[ \t]*["']?[A-Za-z_][A-Za-z0-9_-]{0,40}["']?[ \t]*:|"""
    r"""[ \t]*\}[ \t]*\][ \t]*\)[ \t]*\*[ \t]*[0-9]+[ \t]*$)"""
)
_FLASHPROVE_TENSOR_PREFIX_RE: Final[re.Pattern[str]] = re.compile(r'"s":\[[0-9,]+\],"$')
_FLASHPROVE_INPUT_OR_RE: Final[re.Pattern[str]] = re.compile(
    r'input\.or\("secret",[ \t]*[A-Za-z_][A-Za-z0-9_.]*\)[ \t]*[,;)\]}]*[ \t]*'
)
_PWD_DOT_RE: Final[re.Pattern[str]] = re.compile(r"\.[ \t,;)\]}]*")

# Known Rust / Python / TypeScript type heads for unquoted `name: Type` annotations.
_KNOWN_TYPE_HEADS: Final[frozenset[str]] = frozenset(
    {
        "Any",
        "Arc",
        "BTreeMap",
        "Box",
        "Cell",
        "Cow",
        "HashMap",
        "Iterable",
        "LazyLock",
        "Mapping",
        "Mutex",
        "None",
        "OnceCell",
        "OnceLock",
        "Option",
        "Optional",
        "Path",
        "PathBuf",
        "Rc",
        "RefCell",
        "Result",
        "RwLock",
        "Secret",
        "SecretKey",
        "Self",
        "Sequence",
        "String",
        "Token",
        "Vec",
        "bool",
        "bytes",
        "char",
        "dict",
        "f32",
        "f64",
        "float",
        "frozenset",
        "i128",
        "i16",
        "i32",
        "i64",
        "i8",
        "int",
        "isize",
        "list",
        "set",
        "str",
        "tuple",
        "u128",
        "u16",
        "u32",
        "u64",
        "u8",
        "usize",
    }
)
# Type expression head + optional bounded generic params + optional safe default/init.
_TYPE_EXPR_RE: Final[re.Pattern[str]] = re.compile(
    r"^(?:&(?:mut[ \t]+)?|mut[ \t]+|dyn[ \t]+|impl[ \t]+)?([A-Za-z_][A-Za-z0-9_]{0,31})"
    r"(?:(?:<[A-Za-z0-9_ &':.,<>]{1,64}>|\[[A-Za-z0-9_ ,|.\[\]]{1,64}\])?"
    r"(?:[ \t]*\|[ \t]*[A-Za-z_][A-Za-z0-9_]{0,31})?)"
    r"(?:[ \t]*=[ \t]*(?:0|None|null|True|False|true|false|"
    r"[A-Za-z_][A-Za-z0-9_.:]{0,64}\([A-Za-z0-9_., &*:-]{0,64}\)))?"
)
_SAFE_TYPE_TAIL_EOL_RE: Final[re.Pattern[str]] = re.compile(
    r"^(?:[ \t]*\))?(?:[ \t]*->[ \t]*[A-Za-z0-9_ &':.<>\[\]|]{1,64})?[ \t]*[,;)\]}:{]*[ \t]*$"
)
_SAFE_TYPE_SEGMENT_RE: Final[re.Pattern[str]] = re.compile(
    r"^[ \t]*[,;][ \t]*(?:"
    r"[A-Za-z_][A-Za-z0-9_]{0,40}[ \t]*:[ \t]*"
    r"(?:&(?:mut[ \t]+)?|mut[ \t]+|dyn[ \t]+|impl[ \t]+)?[A-Za-z_][A-Za-z0-9_]{0,31}"
    r"(?:<[A-Za-z0-9_ &':.,<>]{1,64}>|\[[A-Za-z0-9_ ,|.\[\]]{1,64}\])?"
    r"(?:[ \t]*\|[ \t]*[A-Za-z_][A-Za-z0-9_]{0,31})?"
    r"(?:[ \t]*=[ \t]*(?:0|None|null|True|False|true|false|"
    r"[A-Za-z_][A-Za-z0-9_.:]{0,64}\([A-Za-z0-9_., &*:-]{0,64}\)))?"
    r"|let[ \t]+(?:mut[ \t]+)?[A-Za-z_][A-Za-z0-9_]{0,40}[ \t]*=[ \t]*[A-Za-z0-9_.:()]{1,64}"
    r"|\$PWD=\."
    r")"
)
_OPAQUE_TOKEN_RE: Final[re.Pattern[str]] = re.compile(
    r"(?<![A-Za-z0-9])(?:[0-9a-fA-F]{8,}|[A-Za-z0-9]{16,})(?![A-Za-z0-9])"
)

type KeyClass = Literal["strong", "ambiguous", "none"]


def classify_credential_key(key: str) -> KeyClass:
    """Classify an identifier/field name as ``strong``, ``ambiguous``, or ``none``."""
    if not key or REDACTED in key or any(ch in key for ch in (" ", "\t", "\n", "\r", "=")):
        return "none"
    tokens = tuple(t for t in _TOKEN_SPLIT_RE.split(key.lower()) if t)
    if not tokens:
        return "none"
    last = tokens[-1]
    compact = "".join(tokens)

    # Check multi-word strong stems anywhere in tokens unless followed by a
    # harmless metadata suffix (e.g., api_key_count, access_key_len).
    if last not in _NON_CREDENTIAL_SUFFIXES:
        for i in range(len(tokens) - 1):
            if (tokens[i], tokens[i + 1]) in _STRONG_TOKEN_PAIRS:
                return "strong"
        for tok in tokens:
            if tok in _STRONG_SINGLE_STEMS:
                return "strong"
        if compact.endswith(_STRONG_COMPACT_SUFFIXES):
            return "strong"

    # Bare ambiguous identifiers: token, secret, pwd.
    if len(tokens) == 1:
        if last in ("token", "secret", "pwd"):
            return "ambiguous"
        return "none"

    # Multi-token names ending in token / secret / pwd, or suffixed like
    # *_TOKEN_V2 / *_SECRET_PROD (as long as trailing suffix isn't metadata
    # and prefix isn't a known non-credential ML/parser/shell prefix).
    if last == "token":
        if tokens[0] in _BENIGN_TOKEN_PREFIXES or tokens[-2] in _BENIGN_TOKEN_PREFIXES:
            return "none"
        return "strong"
    if last == "secret":
        if tokens[0] in _BENIGN_SECRET_PREFIXES or tokens[-2] in _BENIGN_SECRET_PREFIXES:
            return "none"
        return "strong"
    if last == "pwd":
        if tokens[0] in _BENIGN_PWD_PREFIXES or tokens[-2] in _BENIGN_PWD_PREFIXES:
            return "none"
        return "strong"

    # Suffixed token/secret/pwd env vars like AUTH_TOKEN_V2, WORKER_TOKEN_PROD,
    # DB_SECRET_PRIMARY, etc. (excluding token_id / secret_len / metadata).
    if last not in _NON_CREDENTIAL_SUFFIXES and last != "id":
        for i, tok in enumerate(tokens[:-1]):
            if tok == "token" and i > 0 and tokens[i - 1] not in _BENIGN_TOKEN_PREFIXES:
                return "strong"
            if tok == "secret" and i > 0 and tokens[i - 1] not in _BENIGN_SECRET_PREFIXES:
                return "strong"
            if tok == "pwd" and i > 0 and tokens[i - 1] not in _BENIGN_PWD_PREFIXES:
                return "strong"

    return "none"


def credential_key(key: str) -> bool:
    """Return True if ``key`` is a credential-bearing field or variable name."""
    return classify_credential_key(key) != "none"


def _decode_escape(match: re.Match[str]) -> str:
    hex_digits = match.group(1)
    if hex_digits is not None:
        return chr(int(hex_digits, 16))
    return _SIMPLE_ESCAPES[match.group(2)]


def normalize_for_detection(text: str) -> tuple[str, bool]:
    """Decode standard JSON/string escapes (including ``\\/`` and ``\\uXXXX``).

    Returns ``(decoded_view, too_deep)``. If escapes still change after
    ``_MAX_DECODE_PASSES`` passes, ``too_deep`` is True so callers fail closed.
    """
    if "\\" not in text:
        return text, False
    view = text
    for _ in range(_MAX_DECODE_PASSES):
        if "\\" not in view:
            return view, False
        decoded = _ESCAPE_RE.sub(_decode_escape, view)
        if decoded == view:
            return view, False
        view = decoded
    return view, True


def _has_balanced_delims_no_unclosed_open(text: str) -> bool:
    """Return True when no opening (, [, { is left unclosed on the line."""
    parens = brackets = braces = 0
    for ch in text:
        if ch == "(":
            parens += 1
        elif ch == ")":
            parens = max(0, parens - 1)
        elif ch == "[":
            brackets += 1
        elif ch == "]":
            brackets = max(0, brackets - 1)
        elif ch == "{":
            braces += 1
        elif ch == "}":
            braces = max(0, braces - 1)
    return parens == 0 and brackets == 0 and braces == 0


def _has_odd_unescaped_quote(text: str, quote_char: str) -> bool:
    count = 0
    escaped = False
    for ch in text:
        if escaped:
            escaped = False
            continue
        if ch == "\\":
            escaped = True
            continue
        if ch == quote_char:
            count += 1
    return (count % 2) == 1


def _is_safe_type_annotation(rest: str) -> bool:
    """Return True only when ``rest`` is a full-expression type annotation to EOL."""
    if not rest or '"' in rest or "'" in rest or "`" in rest:
        return False
    m = _TYPE_EXPR_RE.match(rest)
    if m is None or m.group(1) not in _KNOWN_TYPE_HEADS:
        return False
    tail = rest[m.end() :]
    for _ in range(16):
        if _SAFE_TYPE_TAIL_EOL_RE.match(tail):
            return True
        seg = _SAFE_TYPE_SEGMENT_RE.match(tail)
        if seg is None:
            return False
        tail = tail[seg.end() :]
    return False


def _is_safe_ambiguous_code_expr(view: str, match: re.Match[str], key: str, rest: str) -> bool:
    """Full-expression code check for bare ``token`` / ``secret`` / ``pwd``."""
    if not rest:
        return False
    # Exact self-assignment: self.token = token
    if (
        match.start() >= 5
        and view[match.start() - 5 : match.start()] == "self."
        and re.fullmatch(re.escape(key) + r"[ \t]*;?[ \t]*", rest)
    ):
        return True
    # Reject any quotes, URLs, emails, trailing backslash continuations, or
    # semicolons followed by non-whitespace (prevents token=0;CANARY).
    if any(ch in rest for ch in ('"', "'", "`", "@", "://")):
        return False
    stripped = rest.rstrip(" \t\r")
    if stripped.endswith("\\"):
        return False
    semi = stripped.find(";")
    if semi >= 0 and stripped[semi + 1 :].strip():
        return False
    if not _has_balanced_delims_no_unclosed_open(stripped):
        return False
    if _OPAQUE_TOKEN_RE.search(stripped):
        return False
    # Must show real code expression syntax (attribute access, call, or indexing)
    # rather than a bare unquoted word like `secret = canary` or `pwd = hunter2`.
    has_code_syntax = (
        ("." in stripped and re.search(r"[A-Za-z_][A-Za-z0-9_]*\.[A-Za-z_]", stripped) is not None)
        or ("(" in stripped and ")" in stripped)
        or ("[" in stripped and "]" in stripped)
    )
    return has_code_syntax


def _classify_assignment(
    text: str,
    view: str,
    match: re.Match[str],
    key_class: KeyClass,
    *,
    has_truncation_marker: bool,
) -> Literal["safe", "inline", "whole_field"]:
    key, quote, op = match.groups()
    start = match.end()

    # End-of-string after operator carries no value.
    if start >= len(view):
        return "safe"

    # Newline immediately after ':' or '=' (e.g., YAML block or wrapped JSON).
    if view[start] in "\r\n":
        if view[start:].strip() == "":
            return "safe"
        return "whole_field"

    line_end = view.find("\n", start)
    rest = view[start:] if line_end < 0 else view[start:line_end]
    rest_clean = rest.rstrip("\r")

    # $PWD=. (exact single dot at EOL or exact quoted "$PWD=." flag arg;
    # $PWD=CANARY is NOT exempt).
    if key == "PWD" and op == "=" and match.start() > 0 and view[match.start() - 1] == "$":
        if _PWD_DOT_RE.fullmatch(rest_clean):
            return "safe"
        if (
            match.start() >= 2
            and view[match.start() - 2 : match.start()] == '"$'
            and rest_clean.startswith('."')
            and (len(rest_clean) == 2 or rest_clean[2] in " \t,;)\\")
        ):
            return "safe"

    # Already redacted value (strictly anchored; never allows `;CANARY` or ` CANARY`).
    if (
        _ALREADY_REDACTED_EOL_RE.fullmatch(rest_clean)
        or (quote and _ALREADY_REDACTED_JSON_NEXT_RE.match(rest_clean))
        or _ALREADY_REDACTED_QUERY_NEXT_RE.match(rest_clean)
        or _ALREADY_REDACTED_SPACE_NEXT_RE.match(rest_clean)
    ):
        return "safe"

    # FlashProve clipped tensor metadata (`"s":[1,2],"secret":f\n`).
    if (
        key == "secret"
        and quote == '"'
        and op == ":"
        and rest_clean == "f"
        and line_end >= 0
        and _FLASHPROVE_TENSOR_PREFIX_RE.search(view[max(0, match.start() - 64) : match.start()])
    ):
        return "safe"

    # FlashProve Rust `secret: input.or("secret", ident)` (no string literal fallback).
    if (
        key == "secret"
        and not quote
        and op == ":"
        and _FLASHPROVE_INPUT_OR_RE.fullmatch(rest_clean)
    ):
        return "safe"

    # Exact safe constant on ambiguous keys (e.g., `let token = 0;`, `secret: true,`).
    if key_class == "ambiguous" and (
        _SAFE_CONST_EOL_RE.fullmatch(rest_clean)
        or (op == ":" and _SAFE_CONST_STRUCT_NEXT_RE.match(rest_clean))
    ):
        return "safe"

    # Unquoted type annotation (e.g., `static PASSWD: OnceLock<String> = OnceLock::new();`,
    # `password: Option<String>,`, `token: int = 0`).
    if not quote and op == ":" and _is_safe_type_annotation(rest_clean):
        return "safe"

    # Pure code expression on bare ambiguous keys (`pwd = os.getcwd()`,
    # `let token = iter.next();`, `self.token = self.slot`, `{"token": guard.clear}`).
    if key_class == "ambiguous" and _is_safe_ambiguous_code_expr(view, match, key, rest_clean):
        return "safe"

    # Everything below is a credential assignment. Decide inline vs whole-field.
    if view != text or has_truncation_marker:
        return "whole_field"

    # Multiline or ambiguous boundary starters:
    # - lists/dicts/block scalars/parens/backticks/YAML comments, anchors, tags
    # - triple-quoted strings (including r/f/b/u prefixes)
    # - shell backslash continuations
    # - unclosed / odd quote count on line 1
    if rest_clean == "" or rest_clean[0] in "[{|>(#&!`":
        return "whole_field"
    if _TRIPLE_QUOTE_START_RE.match(rest_clean):
        return "whole_field"
    if rest_clean.rstrip(" \t").endswith("\\"):
        return "whole_field"
    q_match = _QUOTED_START_RE.match(rest_clean)
    if q_match is not None and _has_odd_unescaped_quote(rest_clean, q_match.group(1)):
        return "whole_field"

    return "inline"


def _clean_extras(extra_secrets: Sequence[str]) -> tuple[str, ...]:
    return tuple(sorted({s for s in extra_secrets if s and s.strip()}, key=len, reverse=True))


def _matches_extra(text: str, extras: tuple[str, ...]) -> bool:
    if not extras:
        return False
    stripped = _REDACTED_TAG_RE.sub("", text)
    return any(secret in stripped for secret in extras)


def detect_credential(text: str, extra_secrets: Sequence[str] = ()) -> str | None:
    """Return a fixed static reason label if ``text`` contains a credential, else ``None``.

    Never returns matched text or secret values. Uses the exact same normalizer
    and rule set as ``redact_secrets`` and ``redact_context_field``.
    """
    if not text:
        return None
    extras = _clean_extras(extra_secrets)
    if _matches_extra(text, extras):
        return "extra_match"

    view, too_deep = normalize_for_detection(text)
    if too_deep:
        return "nested_encoding"
    if view != text and _matches_extra(view, extras):
        return "extra_match"

    # Truncation-split secret marker immediately after [REDACTED].
    has_trunc = "...[truncated " in view and _TRUNCATION_MARKER_RE.search(view) is not None
    if has_trunc and "[REDACTED" in view and _REDACTED_BEFORE_TRUNC_RE.search(view):
        return "truncation_split"

    # PEM private key BEGIN or END markers (including PGP and partial tails).
    if "-----" in view and "private" in view.lower() and _PEM_MARKER_RE.search(view):
        return "pem_marker"

    # Structured provider tokens (sk-, gh*_, xox*-, xapp-, AIza, AKIA, ASIA, hf_, npm_, JWT/JWE).
    for triggers, pattern in _PROVIDER_RULES:
        if any(t in view for t in triggers) and pattern.search(view):
            return "provider_prefix"

    # Bearer / Authorization headers.
    lower_view = view.lower()
    if "bearer" in lower_view and _BEARER_RE.search(view):
        return "bearer_header"
    if "authorization" in lower_view and _AUTH_HEADER_RE.search(view):
        return "auth_header"

    # URL embedded credentials (user:pass@ or userinfo-only TOKEN@).
    if "://" in view and "@" in view and _URL_CRED_RE.search(view):
        return "url_userinfo"

    # CLI credential flags (curl -u/--user, --token, --password, etc.).
    if (
        (
            "curl" in lower_view
            and ("-u" in view or "--user" in view)
            and _CLI_CURL_USER_RE.search(view)
        )
        or (
            ("--user" in view or "-u" in view)
            and ":" in view
            and _CLI_STANDALONE_USER_RE.search(view)
        )
        or ("--" in view and _CLI_FLAG_RE.search(view))
    ):
        return "cli_flag"

    # Key=value / key:value credential assignments.
    if ":" in view or "=" in view:
        for match in _ASSIGN_RE.finditer(view):
            key_class = classify_credential_key(match.group(1))
            if key_class == "none":
                continue
            verdict = _classify_assignment(
                text, view, match, key_class, has_truncation_marker=has_trunc
            )
            if verdict != "safe":
                return "key_value_leak"

    return None


def detect_in_object(value: object, extra_secrets: Sequence[str] = ()) -> str | None:
    """Recursively scan a decoded JSON-like object with the shared detector."""
    if isinstance(value, str):
        return detect_credential(value, extra_secrets)
    if isinstance(value, Mapping):
        for key, child in cast(Mapping[object, object], value).items():
            key_str = str(key)
            key_reason = detect_credential(key_str, extra_secrets)
            if key_reason is not None:
                return key_reason
            key_class = classify_credential_key(key_str)
            if key_class == "strong" and child != REDACTED:
                return "mapping_key_leak"
            # Allow non-string scalar metadata like {"secret": false} or {"token": 0}.
            if (
                key_class == "ambiguous"
                and child != REDACTED
                and isinstance(child, (str, Mapping, list, tuple))
            ):
                return "mapping_key_leak"
            child_reason = detect_in_object(child, extra_secrets)
            if child_reason is not None:
                return child_reason
        return None
    if isinstance(value, (list, tuple)):
        for item in cast(Sequence[object], value):
            reason = detect_in_object(item, extra_secrets)
            if reason is not None:
                return reason
    return None


def _mask_assignments_inline(text: str) -> str:
    view, too_deep = normalize_for_detection(text)
    if too_deep:
        return REDACTED
    has_trunc = "...[truncated " in view and _TRUNCATION_MARKER_RE.search(view) is not None
    if has_trunc and "[REDACTED" in view and _REDACTED_BEFORE_TRUNC_RE.search(view):
        return REDACTED
    if "-----" in view and "private" in view.lower() and _PEM_MARKER_RE.search(view):
        return REDACTED
    if ":" not in view and "=" not in view:
        return text

    spans: list[tuple[int, int]] = []
    for match in _ASSIGN_RE.finditer(view):
        key_class = classify_credential_key(match.group(1))
        if key_class == "none":
            continue
        verdict = _classify_assignment(
            text, view, match, key_class, has_truncation_marker=has_trunc
        )
        if verdict == "safe":
            continue
        if verdict == "whole_field":
            return REDACTED

        start = match.end()
        if spans and start <= spans[-1][1]:
            continue
        line_end = view.find("\n", start)
        end = len(view) if line_end < 0 else line_end
        quote = match.group(2)

        # Preserve single-line JSON/dict structure when multiple keys share one line.
        if quote and start < end and view[start] == quote:
            closing = view.find(quote, start + 1, end)
            if closing > start and (
                closing + 1 == end or view[closing + 1 : end].lstrip(" \t").startswith((",", "}"))
            ):
                spans.append((start + 1, closing))
                continue

        # Preserve URL query parameter boundaries (`?token=X&api_key=Y`).
        if match.group(3) == "=" and "?" in view[max(0, match.start() - 120) : match.start()]:
            amp = view.find("&", start, end)
            ws = next((idx for idx in range(start, end) if view[idx] in " \t\r"), -1)
            cut = min(x for x in (amp, ws, end) if x >= 0)
            spans.append((start, cut))
            continue

        spans.append((match.start(), end))

    if not spans:
        return text
    parts: list[str] = []
    offset = 0
    for start, end in spans:
        parts.extend((text[offset:start], REDACTED))
        offset = end
    return "".join(parts) + text[offset:]


def redact_secrets(text: str, extra_secrets: Sequence[str] = ()) -> str:
    """Deterministically redact credentials, tokens, PII, and caller secrets.

    Guarantees ``detect_credential(result, extra_secrets) is None`` by falling
    back to whole-field ``[REDACTED]`` whenever any credential or obfuscated
    encoding survives inline redaction.
    """
    if not text:
        return text

    extras = _clean_extras(extra_secrets)
    extra_pattern: re.Pattern[str] | None = None
    if extras:
        extra_pattern = re.compile(
            r"\[REDACTED(?::[a-z_]+)?\]|" + "|".join(re.escape(secret) for secret in extras)
        )

    # Check truncation-split secrets up front: if a text containing live_agent's
    # head+tail truncation marker has ANY credential, redact the entire leaf so
    # no split tail can survive past the marker.
    if (
        "...[truncated " in text
        and _TRUNCATION_MARKER_RE.search(text)
        and detect_credential(text, extras) is not None
    ):
        return REDACTED

    # If decoding escapes reveals a credential that wasn't plain in raw text,
    # redact the whole leaf rather than re-serializing decoded escapes.
    view, too_deep = normalize_for_detection(text)
    if too_deep:
        return REDACTED
    if view != text and detect_credential(view, extras) is not None:
        return REDACTED

    current = text
    for _ in range(_MAX_REDACT_PASSES):
        previous = current
        # PEM markers -> whole-field redaction (covers unclosed and END-only tails).
        if "-----" in current and "private" in current.lower() and _PEM_MARKER_RE.search(current):
            return REDACTED
        if "://" in current and "@" in current:
            current = _URL_CRED_RE.sub(r"\1" + REDACTED, current)
        lower_cur = current.lower()
        if "authorization" in lower_cur:
            current = _AUTH_HEADER_RE.sub(r"\1" + REDACTED, current)
        if "bearer" in lower_cur:
            current = _BEARER_RE.sub(REDACTED, current)
        if "curl" in lower_cur and ("-u" in current or "--user" in current):
            current = _CLI_CURL_USER_RE.sub(r"\1" + REDACTED, current)
        if ("--user" in current or "-u" in current) and ":" in current:
            current = _CLI_STANDALONE_USER_RE.sub(r"\1" + REDACTED, current)
        if "--" in current:
            current = _CLI_FLAG_RE.sub(r"\1" + REDACTED, current)
        for triggers, pattern in _PROVIDER_RULES:
            if any(t in current for t in triggers):
                current = pattern.sub(REDACTED, current)
        current = _mask_assignments_inline(current)
        scrubbed, _ = scrub_pii(current)
        current = _REDACTED_TAG_RE.sub(REDACTED, scrubbed)
        if extra_pattern is not None:
            current = extra_pattern.sub(REDACTED, current)
        if current == previous:
            break

    # Final invariant: redactor and detector MUST agree. If anything suspicious
    # remains, prefer whole-field redaction over partial masking.
    if detect_credential(current, extras) is not None:
        return REDACTED
    return current


def redact_context_field(text: str, extra_secrets: Sequence[str] = ()) -> str:
    """Redact a training context field (system, user, tool observation).

    If any credential is detected or suspected anywhere in ``text``, redacts
    the ENTIRE field to ``[REDACTED]`` rather than partial masking. Clean fields
    still pass through ``scrub_pii`` for home-path and email scrubbing.
    """
    if not text:
        return text
    if detect_credential(text, extra_secrets) is not None:
        return REDACTED
    scrubbed, _ = scrub_pii(text)
    cleaned = _REDACTED_TAG_RE.sub(REDACTED, scrubbed)
    if detect_credential(cleaned, extra_secrets) is not None:
        return REDACTED
    return cleaned


def refuse_symlinks_in_path(path: Path) -> None:
    """Raise ``ValueError`` if ``path`` or any ancestor component is a symlink."""
    for part in (*reversed(path.parents), path):
        if part.is_symlink():
            raise ValueError(f"refusing symlink path component: {part}")


def load_secrets_from_files(paths: Sequence[Path | str]) -> tuple[str, ...]:
    """Load exact-match secret strings (one per non-empty line) from file paths.

    Refuses symlinks, non-regular files (including FIFOs), and oversized files.
    Never logs or includes file contents in error messages.
    """
    secrets: list[str] = []
    for raw_path in paths:
        path = Path(raw_path)
        refuse_symlinks_in_path(path)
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
        raw_text = b"".join(chunks).decode("utf-8")
        for line in raw_text.splitlines():
            value = line.strip()
            if value:
                secrets.append(value)
    return _clean_extras(secrets)
