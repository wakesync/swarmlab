"""Shared linear-time credential normalizer, detector, and redactor for RLVR exports.

Both ``swarmlab.rlvr.trace_harvester`` and ``swarmlab.rlvr.corpus_bridge``
share this single source of truth so redaction and pre-publication detection
cannot disagree.

Invariants:
- Every detector and redactor runs in linear or strictly bounded time (fast-path
  guards, cached line bounds, bounded exemption inspection, linear-time scanners
  for URL userinfo and CLI flags).
- ``normalize_for_detection`` decodes standard JSON/string escapes including
  RFC 8259 ``\\/`` and ``\\uXXXX`` up to a fixed depth bound.
- Exemptions are strictly full-expression allowlists, never prefix skips.
- Fail closed: when a credential assignment, auth header, or CLI flag is
  detected and its full extent is not provably single-line bounded, redact the
  whole field to ``[REDACTED]``.
- ``redact_secrets`` guarantees ``detect_credential(redact_secrets(s, extras), extras) is None``.
- Known live secret values can be loaded from file paths via
  ``load_secrets_from_files`` (refusing symlinks, non-regular files, short
  entries, invalid UTF-8, and oversized files) without leaking paths or values.
"""

from __future__ import annotations

import os
import re
import stat
from collections.abc import Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Final, Literal, cast

from swarmlab.harness.scrub import scrub_pii

REDACTED: Final[str] = "[REDACTED]"
_REDACTED_TAG_RE: Final[re.Pattern[str]] = re.compile(r"\[REDACTED(?::[a-z_]+)?\]")
_SECRET_REDACTED_TAG_RE: Final[re.Pattern[str]] = re.compile(
    r"\[REDACTED:(?!home_path\]|email\])[a-z_]+\]"
)
_MAX_DECODE_PASSES: Final[int] = 8
_MAX_REDACT_PASSES: Final[int] = 6
_MAX_SECRET_FILE_BYTES: Final[int] = 1024 * 1024
_MIN_SECRET_FILE_ENTRY_LEN: Final[int] = 4
_MAX_EXEMPT_REST_LEN: Final[int] = 256
_MAX_INLINE_SCALAR_LEN: Final[int] = 512
_MAX_INLINE_QUOTED_LEN: Final[int] = 4096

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
    # Stripe live secret and restricted keys.
    (
        ("sk" + "_live_", "rk" + "_live_"),
        re.compile(r"(?<![A-Za-z0-9])(?:sk|rk)" + r"_live_[A-Za-z0-9]{16,}"),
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
    # Slack bot/user/rotation/app-level tokens and incoming webhooks.
    (
        ("xox", "xapp-", "hooks.slack.com/services/"),
        re.compile(
            r"(?<![A-Za-z0-9])(?:"
            + r"xox"
            + r"[abprs]-[A-Za-z0-9_-]{6,}|"
            + r"xox"
            + r"e-(?:[0-9]-)?[A-Za-z0-9._-]{8,}[A-Za-z0-9_-]|"
            + r"xapp-\d-[A-Za-z0-9_-]{8,}|"
            + r"hooks\.slack\.com/services/T[A-Z0-9]{6,}/B[A-Z0-9]{6,}/[A-Za-z0-9]{16,})"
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
    # Hugging Face, npm, PyPI, and SendGrid tokens.
    (
        ("hf_",),
        re.compile(r"(?<![A-Za-z0-9])hf_[A-Za-z0-9]{16,}"),
    ),
    (
        ("npm_",),
        re.compile(r"(?<![A-Za-z0-9])npm_[A-Za-z0-9]{16,}"),
    ),
    (
        ("pypi-",),
        re.compile(r"(?<![A-Za-z0-9])pypi-[A-Za-z0-9_-]{16,}"),
    ),
    (
        ("SG.",),
        re.compile(r"(?<![A-Za-z0-9])SG\.[A-Za-z0-9_-]{16,}\.[A-Za-z0-9_-]{16,}"),
    ),
    # JWT (3-part JWS) and JWE (5-part JWE, supporting empty direct-mode key
    # segment and optional base64 '=' padding). Disjoint character sets between
    # segments guarantee strictly linear O(N) scan.
    (
        ("eyJ",),
        re.compile(
            r"(?<![A-Za-z0-9])eyJ[A-Za-z0-9_-]+"
            r"(?:\.[A-Za-z0-9_-]*\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+={0,2}"
            r"|\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+={0,2})"
        ),
    ),
)

# Standalone Bearer tokens outside an Authorization header (including newline
# between "Bearer" and the token). Disjoint \s and token char sets stay O(N).
_BEARER_RE: Final[re.Pattern[str]] = re.compile(
    r"(?i)(?<![A-Za-z0-9])Bearer\s+(?!\[REDACTED(?::[a-z_]+)?\])[A-Za-z0-9._~+/=-]{8,}"
)

# HTTP Authorization header start (including col-0 or whitespace-preceded +/- prefixes).
_AUTH_HEADER_START_RE: Final[re.Pattern[str]] = re.compile(
    r"(?im)(?:^[+-]|(?<=[\s])[+-]|(?<![A-Za-z0-9_-]))Authorization[ \t]*:"
)
_AUTH_ALREADY_REDACTED_EOL_RE: Final[re.Pattern[str]] = re.compile(
    r"""(?:(?:Bearer|Basic|Token)[ \t]+)?["']?\[REDACTED(?::[a-z_]+)?\]["']?[ \t,;)\]}]*"""
)
_AUTH_ALREADY_REDACTED_JSON_NEXT_RE: Final[re.Pattern[str]] = re.compile(
    r"""["'](?:(?:Bearer|Basic|Token)[ \t]+)?\[REDACTED(?::[a-z_]+)?\]["']"""
    r"""[ \t]*,[ \t]*["'][A-Za-z0-9_-]{1,64}["'][ \t]*:"""
)
_AUTH_SIMPLE_SINGLE_LINE_RE: Final[re.Pattern[str]] = re.compile(
    r"""(?i)(?:Bearer|Basic|Token)[ \t]+[^\s"'`,;()\[\]{}]+"""
)
_AUTH_SCHEME_ONLY_RE: Final[re.Pattern[str]] = re.compile(
    r"(?i)(?:apikey|aws4-hmac-sha256|basic|bearer|digest|oauth|token)\s*+$"
)

# URL authority scanner charsets (linear-time, no length cap, handles '@' in passwords).
_SCHEME_CHARS: Final[frozenset[str]] = frozenset(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+.-"
)
_URL_AUTHORITY_STOP: Final[frozenset[str]] = frozenset(" \t\r\n/?#\"'`<>")

# CLI credential flag matchers.
_CLI_NAMED_FLAG_RE: Final[re.Pattern[str]] = re.compile(
    r"""(?m)(?:^[+-](?=--)|(?<![A-Za-z0-9_-]))(-{1,2}([A-Za-z_][A-Za-z0-9_-]{1,63})(?:=[ \t]*|[ \t]+))"""
)
_CLI_CURL_CMD_RE: Final[re.Pattern[str]] = re.compile(r"(?im)(?:^[+-]|(?<![A-Za-z0-9_.-]))curl\b")
# Match --user / --proxy-user, -u / -U, and clustered boolean short flags ending
# in u/U (e.g. `curl -su user:pass`, `curl -fsSLu user:pass`). Excludes arg-taking
# short flags like -o/-X/-T so `curl -oout.txt` or `curl -XPUT` never false-match.
_CLI_CURL_USER_FLAG_RE: Final[re.Pattern[str]] = re.compile(
    r"(?<![A-Za-z0-9_-])(?:--(?:proxy-)?user(?:=[ \t]*|[ \t]+)|-[sSfLkiIvgNOJ46qGnlBa0123]{0,12}[uU][ \t]*)"
)
_CLI_USER_FLAG_RE: Final[re.Pattern[str]] = re.compile(
    r"(?<![A-Za-z0-9_-])(?:--user(?:=[ \t]*|[ \t]+)|-u[ \t]+)"
)
_CLI_TOOL_SHORT_PASS_RE: Final[re.Pattern[str]] = re.compile(
    r"(?im)(?:^[+-]|(?<![A-Za-z0-9_.-]))(mysql|mariadb|mysqldump|sshpass|redis-cli)\b"
)
_CLI_MYSQL_P_RE: Final[re.Pattern[str]] = re.compile(r"(?<![A-Za-z0-9_-])-p(?![ \t\r\n]|$)")
_CLI_SSHPASS_P_RE: Final[re.Pattern[str]] = re.compile(r"(?<![A-Za-z0-9_-])-p[ \t]*")
_CLI_REDIS_A_RE: Final[re.Pattern[str]] = re.compile(r"(?<![A-Za-z0-9_-])-a(?:[ \t]+|(?=[\\]))")
_SHELL_CMD_SEP_RE: Final[re.Pattern[str]] = re.compile(r"[;|&`\n]")

# Pure non-wrapper Unix commands where `-u` is NOT a user:password credential flag.
# Command wrappers and interpreters (bash, sh, zsh, env, python, python3, xargs,
# find, awk, sed, grep, rg) are intentionally excluded so wrapped/nested commands
# such as `python3 sync.py -u user:pass` or `env FOO=1 http -u user:pass` are scanned.
_NON_AUTH_DASH_U_COMMANDS: Final[frozenset[str]] = frozenset(
    {
        "cat",
        "chmod",
        "chown",
        "comm",
        "cp",
        "cut",
        "date",
        "diff",
        "git",
        "head",
        "id",
        "join",
        "ln",
        "ls",
        "mkdir",
        "mv",
        "patch",
        "ps",
        "rm",
        "set",
        "sort",
        "tail",
        "tar",
        "tee",
        "touch",
        "tr",
        "uniq",
        "unzip",
        "wc",
        "zip",
    }
)

# Assignment / mapping / subscript key matcher.
# - Allows column-0 diff +/- prefixes (e.g. `-api_key: secret`).
# - Bounded identifier length prevents O(N^2) on long identifier runs.
# - Allows optional closing quote + optional ']' for subscript assignments like
#   `os.environ["OPENAI_API_KEY"] = ...` and `headers["Authorization"] = ...`,
#   plus optional markdown bold/backtick wrappers like `**API key**: ...`.
# - Excludes `::` (Rust/C++ path separator) via `(?<!:):(?!=|:)`.
_ASSIGN_RE: Final[re.Pattern[str]] = re.compile(
    r"""(?m)(?:^[+-]|(?<=[\s])[+-]|(?<![A-Za-z0-9_-]))([A-Za-z_][A-Za-z0-9_-]{0,63})(?:(["'])(?:\])?|\*\*|`)?[ \t]*"""
    r"""(:=|===|==|(?<!:):(?!=|:)|=(?!=))[ \t]*"""
)

# Multi-word prose pairs (e.g. "API key: <value>", "Client secret: <value>") share
# _STRONG_TOKEN_PAIRS; second words that can trigger a single-word lookback.
_PROSE_PAIR_SECOND_WORDS: Final[frozenset[str]] = frozenset({"key", "token", "secret", "seed"})

# Env/dict lookup defaults and 2-element credential tuples/lists.
_CALL_CRED_ARG_RE: Final[re.Pattern[str]] = re.compile(
    r"""(?<![A-Za-z0-9_])(?:getenv|putenv|setenv|setdefault|get)[ \t]*\("""
    r"""[ \t\r\n]{0,32}(["'])([A-Za-z_][A-Za-z0-9_-]{0,63})\1"""
    r"""[ \t\r\n]{0,32},[ \t\r\n]{0,32}(?:default[ \t]*=[ \t]*)?"""
)
_TUPLE_CRED_PAIR_RE: Final[re.Pattern[str]] = re.compile(
    r"""(?<![A-Za-z0-9_])([(\[])[ \t\r\n]{0,32}(["'])([A-Za-z_][A-Za-z0-9_-]{0,63})\2"""
    r"""[ \t\r\n]{0,32},[ \t\r\n]{0,32}"""
)
# Env lookup followed by a fallback operator: `os.getenv("API_KEY") or "<val>"`,
# `os.environ["API_KEY"] or "<val>"`, `process.env.API_KEY || "<val>"` (also `??`).
_ENV_FALLBACK_RE: Final[re.Pattern[str]] = re.compile(
    r"""(?<![A-Za-z0-9_])(?:"""
    r"""(?:getenv|environ\.get)\([ \t]{0,32}["'](?P<call>[A-Za-z_][A-Za-z0-9_]{0,63})["'][^()\r\n]{0,64}\)"""
    r"""|environ\[["'](?P<item>[A-Za-z_][A-Za-z0-9_]{0,63})["']\]"""
    r"""|process\.env(?:\.(?P<attr>[A-Za-z_][A-Za-z0-9_]{0,63})|\[["'](?P<key>[A-Za-z_][A-Za-z0-9_]{0,63})["']\])"""
    r""")(?:\.strip\(\))?[ \t\r\n]{0,32}(?:or(?![A-Za-z0-9_])|\|\||\?\?)[ \t\r\n]{0,32}"""
)
_STR_PREFIX_RE: Final[re.Pattern[str]] = re.compile(r"(?i)(?:rb|br|rf|fr|[rbuft])(?=['\"])")

# .netrc single-line and multiline credential entries.
_NETRC_INLINE_CTX_RE: Final[re.Pattern[str]] = re.compile(
    r"(?i)(?:^|[ \t])(?:machine[ \t]+\S+|login[ \t]+\S+|account[ \t]+\S+|default\b)"
)
_NETRC_PASSWORD_RE: Final[re.Pattern[str]] = re.compile(
    r"(?i)(?<![A-Za-z0-9_-])password[ \t]+(?![=:])"
)

# Fish `set -x` / `set -gx` / `set --export` and csh/tcsh `setenv` exports.
_FISH_SET_RE: Final[re.Pattern[str]] = re.compile(
    r"(?m)(?:^[+-]|(?<=[\s;|&`])[+-]?|(?<![A-Za-z0-9_-]))"
    r"set[ \t]+((?:(?:--(?:export|global|universal|local|function|unexport|path|prepend|append|erase|query|show)|-[A-Za-z]{1,6})[ \t]+){1,6})"
    r"([A-Za-z_][A-Za-z0-9_]{0,63})[ \t]+"
)
_SETENV_RE: Final[re.Pattern[str]] = re.compile(
    r"(?m)(?:^[+-]|(?<=[\s;|&`])[+-]?|(?<![A-Za-z0-9_-]))setenv[ \t]+([A-Za-z_][A-Za-z0-9_]{0,63})[ \t]+"
)

# XML credential elements (`<api_key>...</api_key>`, `<ns:password>...</ns:password>`).
_XML_CLOSE_TAG_RE: Final[re.Pattern[str]] = re.compile(r"</([A-Za-z_][A-Za-z0-9_.:-]{0,96})[ \t]*>")
_XML_OPEN_TAG_RE: Final[re.Pattern[str]] = re.compile(
    r"<([A-Za-z_][A-Za-z0-9_.:-]{0,96})(?:[ \t][^<>]{0,256})?>"
)

_CAMEL_BOUNDARY_2_RE: Final[re.Pattern[str]] = re.compile(r"([A-Z]+)([A-Z][a-z])")
_CAMEL_BOUNDARY_1_RE: Final[re.Pattern[str]] = re.compile(r"([a-z0-9])([A-Z])")
_TOKEN_SPLIT_RE: Final[re.Pattern[str]] = re.compile(r"[^a-z0-9]+")

_PLURAL_TO_SINGULAR: Final[dict[str, str]] = {
    "accesskeys": "accesskey",
    "apikeys": "apikey",
    "boardseeds": "boardseed",
    "cookies": "cookie",
    "credentials": "credential",
    "encryptionkeys": "encryptionkey",
    "keys": "key",
    "passphrases": "passphrase",
    "passwds": "passwd",
    "passwords": "password",
    "privatekeys": "privatekey",
    "secretkeys": "secretkey",
    "secrets": "secret",
    "signingkeys": "signingkey",
    "tokens": "token",
}

# Trailing suffixes that indicate non-credential metadata/metrics rather than
# environment/version suffixes (_prod, _v2, _primary, _hex, _value, etc.).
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
        "accesskey",
        "apikey",
        "authorization",
        "boardseed",
        "cookie",
        "credential",
        "encryptionkey",
        "passphrase",
        "passwd",
        "password",
        "privatekey",
        "secretkey",
        "signingkey",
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
    "credential",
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

_BENIGN_PASS_PREFIXES: Final[frozenset[str]] = frozenset(
    {
        "all",
        "backward",
        "band",
        "build",
        "by",
        "can",
        "check",
        "clean",
        "compile",
        "did",
        "early",
        "fast",
        "final",
        "first",
        "forward",
        "full",
        "gc",
        "has",
        "high",
        "in",
        "ir",
        "is",
        "last",
        "late",
        "lint",
        "low",
        "main",
        "max",
        "min",
        "multi",
        "next",
        "no",
        "num",
        "one",
        "opt",
        "out",
        "post",
        "pre",
        "prev",
        "render",
        "run",
        "second",
        "should",
        "single",
        "skip",
        "slow",
        "sub",
        "test",
        "third",
        "two",
        "type",
        "verify",
        "will",
    }
)

# Full-expression regexes for strictly allowlisted safe code expressions.
_ALREADY_REDACTED_EOL_RE: Final[re.Pattern[str]] = re.compile(
    r"""["']?\[REDACTED(?::[a-z_]+)?\]["']?[ \t,;)\]}]*"""
)
_ALREADY_REDACTED_JSON_NEXT_RE: Final[re.Pattern[str]] = re.compile(
    r"""["']\[REDACTED(?::[a-z_]+)?\]["'][ \t]*,[ \t]*["'][A-Za-z0-9_-]{1,64}["'][ \t]*:"""
)
# Same value shape, capturing the opening and closing quotes around the marker.
_REDACTED_VALUE_RE: Final[re.Pattern[str]] = re.compile(
    r"""(?:(?:Bearer|Basic|Token)[ \t]+)?(["']?)\[REDACTED(?::[a-z_]+)?\](["']?)"""
)
# scrub_text replaces a whole `password = "..."` assignment, key included, with this tag.
_SCRUBBED_ASSIGNMENT_TAG: Final[str] = "[REDACTED:credential]"
_ALREADY_REDACTED_QUERY_NEXT_RE: Final[re.Pattern[str]] = re.compile(
    r"""\[REDACTED(?::[a-z_]+)?\]&[A-Za-z0-9_-]{1,64}="""
)
_SAFE_CONST_EOL_RE: Final[re.Pattern[str]] = re.compile(
    r"""(?:[0-9]{1,2}|None|null|True|False|true|false|bool|input\.secret)[ \t]*[,;)\]}]*[ \t]*"""
)
_SAFE_CONST_STRUCT_NEXT_RE: Final[re.Pattern[str]] = re.compile(
    r"""(?:[0-9]{1,2}|None|null|True|False|true|false|bool|input\.secret)"""
    r"""(?:"""
    r"""[ \t]*[\}\]]+[ \t]*(?:,[ \t]*(?:[\{\[]|["'][A-Za-z0-9_.-]{1,64}["'][ \t]*:)|$|\r|\n|[\}\]]|[ \t]*\)[ \t]*\*[ \t]*[0-9]+[ \t]*$)"""
    r"""|[ \t]*,[ \t]*["']?[A-Za-z_][A-Za-z0-9_.-]{0,63}["']?[ \t]*:"""
    r""")"""
)
_FLASHPROVE_TENSOR_PREFIX_RE: Final[re.Pattern[str]] = re.compile(r'"s":\[[0-9,]+\],"$')
_FLASHPROVE_INPUT_OR_RE: Final[re.Pattern[str]] = re.compile(
    r'input\.or\("secret",[ \t]*[A-Za-z_][A-Za-z0-9_.]*\)[ \t]*[,;)\]}]*[ \t]*'
)

# Read-only environment variable lookups with no literal secret fallback
# (e.g. `api_key = os.environ["OPENAI_API_KEY"]`, `api_key = os.getenv("API_KEY")`).
_SAFE_ENV_LOOKUP_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:"
    r"""os\.environ\[(?:\.\.\.|["'][A-Za-z_][A-Za-z0-9_]{0,63}["']|[a-z_][a-z0-9_]{0,31})\](?:\.strip\(\))?"""
    r"""|(?:os\.environ\.get|os\.getenv)\([ \t]*(?:["'][A-Za-z_][A-Za-z0-9_]{0,63}["']|[a-z_][a-z0-9_]{0,31})(?:[ \t]*,[ \t]*(?:None|""|''|["']\[REDACTED\]["']))?[ \t]*\)(?:\.strip\(\))?"""
    r"""|(?:std::)?env::var\([ \t]*(?:["'][A-Za-z_][A-Za-z0-9_]{0,63}["']|[a-z_][a-z0-9_]{0,31})[ \t]*\)(?:\.(?:ok|unwrap)\(\))?\??"""
    r"""|process\.env(?:\.[A-Za-z_][A-Za-z0-9_]{0,63}|\[["'][A-Za-z_][A-Za-z0-9_]{0,63}["']\])"""
    r")[ \t]*[,;)\]}]*[ \t]*"
)

# Safe single-line Python `def` body after a typed parameter list `...):`
# (e.g. `def tokenize(token: str): return token.strip()`). Forbids quotes,
# uppercase identifiers, and digits in identifiers so literal secrets never pass.
_SAFE_INLINE_DEF_BODY_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:pass|\.\.\."
    r"|return[ \t]+(?:"
    r"None|True|False|[0-9]{1,2}"
    r"|[a-z_]{1,32}(?:\.[a-z_]{1,32}){0,3}(?:\([ \t]*(?:[a-z_]{1,32}(?:\.[a-z_]{1,32})?(?:[ \t]*,[ \t]*[a-z_]{1,32}(?:\.[a-z_]{1,32})?){0,3})?[ \t]*\)"
    r"(?:\.[a-z_]{1,32}\(\)){0,3})?"
    r"))[ \t]*;?[ \t]*"
)

# Safe argument atom for ambiguous bare `token` / `secret` / `pwd` constructor/call expressions.
_SAFE_CODE_ATOM: Final[str] = (
    r"(?:(?:&(?:mut[ \t]+)?|\*)?[a-z_]{1,32}(?:\.[a-z_]{1,32}){0,2}(?:\(\))?"
    r"|[A-Z][a-zA-Z]{1,31}::[A-Za-z]{1,31}(?:\(\))?"
    r"|None|null|True|False|true|false|[0-9]{1,2})"
)
_SAFE_CODE_ARGS: Final[str] = (
    rf"(?:[ \t]*{_SAFE_CODE_ATOM}(?:[ \t]*,[ \t]*{_SAFE_CODE_ATOM}){{0,5}}[ \t]*,?[ \t]*)?"
)

# Strict full-line allowlist for ambiguous bare `token` / `secret` / `pwd` code.
# Zero digits inside identifiers, zero comments, zero quotes, zero literal secrets.
_SAFE_AMBIGUOUS_CODE_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:"
    r"self\.[a-z_]{1,32}(?:[ \t]*,[ \t]*self\.[a-z_]{1,32}){0,6}"
    rf"|Token::new\((?:\.\.\.|{_SAFE_CODE_ARGS})\)"
    rf"|next\({_SAFE_CODE_ARGS}\)"
    r"|[a-z_]{1,32}\(\)"
    r"|[a-z_]{1,32}\.(?:[a-z_]{1,32}|[A-Z][a-z]{1,31})\(\)"
    r"|[a-z_]{1,32}\.[a-z_]{1,32}"
    r"|[a-z_]{1,32}\[(?:[a-z_]{1,32}|[0-9]{1,2})\]"
    r")[ \t]*[,;)\]}]*[ \t]*"
)
_SAFE_AMBIGUOUS_EQ_RE: Final[re.Pattern[str]] = re.compile(
    r"[a-z_]{1,32}(?:\.[a-z_]{1,32})?[ \t]*[:{);,}\]]?[ \t]*"
)

# Provably single-line bounded unquoted scalar value (for inline assignment masking).
_SIMPLE_SCALAR_VALUE_RE: Final[re.Pattern[str]] = re.compile(r"""[^\s"'`()\[\]{}<>#\\,;|&$!*]+""")
# Possessive so a long whitespace run before other text cannot backtrack in O(N^2).
_AFTER_QUOTED_EOL_RE: Final[re.Pattern[str]] = re.compile(r"[ \t]*+[,;}\])]*+[ \t]*+$")
_AFTER_QUOTED_JSON_NEXT_RE: Final[re.Pattern[str]] = re.compile(
    r"""[ \t]*,[ \t]*["'][A-Za-z0-9_-]{1,64}["'][ \t]*:"""
)

# Known Rust / Python / TypeScript type heads for unquoted `name: Type` annotations.
_KNOWN_TYPE_HEADS: Final[frozenset[str]] = frozenset(
    {
        "Any",
        "Arc",
        "BTreeMap",
        "Box",
        "Cell",
        "Cow",
        "Error",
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

_TYPE_QUAL_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:&(?:'(?:static|[a-z])\b[ \t]*)?(?:mut[ \t]+)?|mut[ \t]+|dyn[ \t]+|impl[ \t]+)"
)
_TYPE_IDENT_RE: Final[re.Pattern[str]] = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,31}")
_TYPE_LIFETIME_RE: Final[re.Pattern[str]] = re.compile(r"'(?:static|[a-z])\b")
_TYPE_SMALL_INT_RE: Final[re.Pattern[str]] = re.compile(r"[0-9]{1,4}\b")
_TYPE_SAFE_DEFAULT_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:None|null|True|False|true|false|[0-9]{1,2}\b"
    r"|([A-Za-z_][A-Za-z0-9_]{0,31})::(?:new|default)\(\)"
    r"|[a-z_]{1,32}\(\))"
)
_TYPE_PARAM_NEXT_RE: Final[re.Pattern[str]] = re.compile(
    r"[,;][ \t]*[A-Za-z_][A-Za-z0-9_]{0,40}[ \t]*:[ \t]*"
)
_TYPE_SAFE_STMT_NEXT_RE: Final[re.Pattern[str]] = re.compile(
    r"[,;][ \t]*(?:let[ \t]+(?:mut[ \t]+)?[a-z_]{1,32}[ \t]*=[ \t]*[a-z_]{1,16}(?![A-Za-z0-9_])|\$PWD=\.)"
)
_TYPE_END_PUNCT_RE: Final[re.Pattern[str]] = re.compile(r"[ \t]*[,;)\]}:{]*[ \t]*$")

type KeyClass = Literal["strong", "ambiguous", "none"]


def _split_key_tokens(key: str) -> tuple[str, ...]:
    expanded = _CAMEL_BOUNDARY_2_RE.sub(r"\1_\2", key)
    expanded = _CAMEL_BOUNDARY_1_RE.sub(r"\1_\2", expanded)
    return tuple(t for t in _TOKEN_SPLIT_RE.split(expanded.lower()) if t)


# Narrow exact-match non-credential token metric identifiers (does not exempt
# credential names like secret_bytes, api_key_bytes, or used_api_tokens).
_EXACT_BENIGN_KEY_TOKENS: Final[frozenset[tuple[str, ...]]] = frozenset(
    {
        ("used", "tokens"),
        ("added", "tokens"),
        ("own", "tokens"),
        ("token", "bytes"),
    }
)

_NEXT_LINE_STR_CONT_RE: Final[re.Pattern[str]] = re.compile(r"""(?:[rRbBuUfF]{0,2}["']|[+.])""")


@lru_cache(maxsize=4096)
def classify_credential_key(key: str) -> KeyClass:
    """Classify an identifier/field name as ``strong``, ``ambiguous``, or ``none``."""
    if not key or REDACTED in key or any(ch in key for ch in (" ", "\t", "\n", "\r", "=")):
        return "none"
    tokens = _split_key_tokens(key)
    if not tokens:
        return "none"
    if tokens in _EXACT_BENIGN_KEY_TOKENS:
        return "none"
    norm = tuple(_PLURAL_TO_SINGULAR.get(t, t) for t in tokens)
    last = tokens[-1]
    norm_last = norm[-1]
    compact = "".join(norm)

    # Multi-word or single-stem strong credentials unless followed by harmless
    # metadata/metric suffixes (e.g., api_key_count, access_key_len).
    if last not in _NON_CREDENTIAL_SUFFIXES:
        for i in range(len(norm) - 1):
            if (norm[i], norm[i + 1]) in _STRONG_TOKEN_PAIRS:
                return "strong"
        for tok in norm:
            if tok in _STRONG_SINGLE_STEMS:
                return "strong"
        if compact.endswith(_STRONG_COMPACT_SUFFIXES):
            return "strong"

    # Bare ambiguous identifiers: token, secret, secrets, pwd.
    if len(tokens) == 1:
        if last in ("token", "secret", "secrets", "pwd"):
            return "ambiguous"
        return "none"

    # Multi-token names ending in token/tokens, secret/secrets, pwd, or pass.
    # Only check the immediately preceding token (`tokens[-2]`), never `tokens[0]`,
    # so names like TEST_DB_PASS, NEW_DISCORD_TOKEN, or OLD_STRIPE_TOKEN stay strong.
    if norm_last == "token":
        if tokens[-2] in _BENIGN_TOKEN_PREFIXES:
            return "none"
        return "strong"
    if norm_last == "secret":
        if tokens[-2] in _BENIGN_SECRET_PREFIXES:
            return "none"
        return "strong"
    if norm_last == "pwd":
        if tokens[-2] in _BENIGN_PWD_PREFIXES:
            return "none"
        return "strong"
    if last == "pass":
        if tokens[-2] in _BENIGN_PASS_PREFIXES:
            return "none"
        return "strong"

    # Suffixed token/secret/pwd/pass env vars (including leading-stem forms like
    # TOKEN_PROD, SECRET_V2, PWD_PROD, TOKEN_VALUE, SECRET_HEX, DB_PASS_PROD).
    if last not in _NON_CREDENTIAL_SUFFIXES and last != "id":
        for i, tok in enumerate(norm[:-1]):
            if tok == "token" and (i == 0 or tokens[i - 1] not in _BENIGN_TOKEN_PREFIXES):
                return "strong"
            if tok == "secret" and (i == 0 or tokens[i - 1] not in _BENIGN_SECRET_PREFIXES):
                return "strong"
            if tok == "pwd" and (i == 0 or tokens[i - 1] not in _BENIGN_PWD_PREFIXES):
                return "strong"
            if tok == "pass" and i > 0 and tokens[i - 1] not in _BENIGN_PASS_PREFIXES:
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


def _skip_ws(s: str, pos: int) -> int:
    n = len(s)
    while pos < n and s[pos] in " \t":
        pos += 1
    return pos


def _parse_type_expr(s: str, pos: int, depth: int = 0) -> int | None:
    """Strictly parse a known type expression; every identifier must be allowlisted."""
    if depth > 4:
        return None
    pos = _skip_ws(s, pos)
    n = len(s)
    if pos >= n:
        return None

    qual = _TYPE_QUAL_RE.match(s, pos)
    if qual is not None:
        pos = _skip_ws(s, qual.end())
        if pos >= n:
            return None

    if s.startswith("()", pos):
        pos += 2
    elif s[pos] == "[":
        # Rust slice or fixed-size array type: [u8], [u8; 32].
        inner = _parse_type_expr(s, pos + 1, depth + 1)
        if inner is None:
            return None
        inner = _skip_ws(s, inner)
        if inner < n and s[inner] == ";":
            inner = _skip_ws(s, inner + 1)
            size_m = _TYPE_SMALL_INT_RE.match(s, inner)
            if size_m is None:
                return None
            inner = _skip_ws(s, size_m.end())
        if inner >= n or s[inner] != "]":
            return None
        pos = inner + 1
    else:
        ident = _TYPE_IDENT_RE.match(s, pos)
        if ident is None or ident.group(0) not in _KNOWN_TYPE_HEADS:
            return None
        pos = ident.end()
        if pos < n and s[pos] in "<[":
            close_ch = ">" if s[pos] == "<" else "]"
            pos += 1
            for _ in range(16):
                pos = _skip_ws(s, pos)
                if pos >= n:
                    return None
                lt = _TYPE_LIFETIME_RE.match(s, pos)
                if lt is not None:
                    pos = lt.end()
                else:
                    sub = _parse_type_expr(s, pos, depth + 1)
                    if sub is None:
                        return None
                    pos = sub
                pos = _skip_ws(s, pos)
                if pos < n and s[pos] == ",":
                    pos += 1
                    continue
                if pos < n and s[pos] == close_ch:
                    pos += 1
                    break
                return None
            else:
                return None

    # Optional union type: `T | U` where U must also be a known type.
    after = _skip_ws(s, pos)
    if after < n and s[after] == "|":
        rhs = _parse_type_expr(s, after + 1, depth + 1)
        if rhs is None:
            return None
        return rhs
    return pos


def _parse_safe_default(s: str, pos: int) -> int | None:
    pos = _skip_ws(s, pos)
    m = _TYPE_SAFE_DEFAULT_RE.match(s, pos)
    if m is None:
        return None
    ctor_head = m.group(1)
    if ctor_head is not None and ctor_head not in _KNOWN_TYPE_HEADS:
        return None
    return m.end()


def _is_safe_type_annotation(rest: str) -> bool:
    """Return True only when ``rest`` is a strict full-line type annotation to EOL."""
    if not rest or len(rest) > _MAX_EXEMPT_REST_LEN:
        return False
    if any(ch in rest for ch in ('"', "`", "#", "!")):
        return False
    pos = _parse_type_expr(rest, 0)
    if pos is None:
        return False
    n = len(rest)

    for _ in range(16):
        pos = _skip_ws(rest, pos)
        if pos < n and rest[pos] == "=":
            default_end = _parse_safe_default(rest, pos + 1)
            if default_end is None:
                return False
            pos = _skip_ws(rest, default_end)

        # Check clean EOL (optionally closing paren + `-> ReturnType` + punctuation,
        # or a strictly allowlisted single-line Python `def` body after `):`).
        end_pos = pos
        saw_close_paren = False
        if end_pos < n and rest[end_pos] == ")":
            saw_close_paren = True
            end_pos = _skip_ws(rest, end_pos + 1)
        if rest.startswith("->", end_pos):
            ret_end = _parse_type_expr(rest, end_pos + 2)
            if ret_end is None:
                return False
            end_pos = _skip_ws(rest, ret_end)
        if _TYPE_END_PUNCT_RE.match(rest, end_pos) is not None:
            return True
        if saw_close_paren and end_pos < n and rest[end_pos] == ":":
            inline_body = rest[end_pos + 1 :].strip()
            if _SAFE_INLINE_DEF_BODY_RE.fullmatch(inline_body) is not None:
                return True

        # Otherwise only another typed parameter, strictly lowercase `let x = y`,
        # or literal `$PWD=.` is allowed.
        next_param = _TYPE_PARAM_NEXT_RE.match(rest, pos)
        if next_param is not None:
            next_type = _parse_type_expr(rest, next_param.end())
            if next_type is None:
                return False
            pos = next_type
            continue
        next_stmt = _TYPE_SAFE_STMT_NEXT_RE.match(rest, pos)
        if next_stmt is not None:
            pos = next_stmt.end()
            continue
        return False

    return False


def _is_safe_ambiguous_code_expr(
    view: str, match: re.Match[str], key: str, quote: str | None, op: str, rest: str
) -> bool:
    """Strict full-line code allowlist for bare ``token`` / ``secret`` / ``pwd``."""
    if not rest or len(rest) > 128:
        return False
    if any(ch in rest for ch in ('"', "'", "`", "@", "://", "#", "!", "\\")):
        return False
    # Exact self-assignment: self.token = token
    key_start = match.start(1)
    if (
        not quote
        and key_start >= 5
        and view[key_start - 5 : key_start] == "self."
        and re.fullmatch(re.escape(key) + r"[ \t]*;?[ \t]*", rest)
    ):
        return True
    # Safe equality comparison against a lowercase identifier: `token == other`.
    if not quote and op in ("==", "===") and _SAFE_AMBIGUOUS_EQ_RE.fullmatch(rest):
        return True
    return _SAFE_AMBIGUOUS_CODE_RE.fullmatch(rest) is not None


def _line_indent_after_diff(view: str, line_start: int, line_end: int) -> int:
    pos = line_start
    if pos < line_end and view[pos] in "+-":
        pos += 1
    indent = 0
    while pos < line_end and view[pos] in " \t":
        indent += 4 if view[pos] == "\t" else 1
        pos += 1
    return indent


class _LineLookahead:
    """Memoized lookahead past blank and comment lines of one text.

    Each scan stores the range of line starts that share its answer. Callers query
    in increasing order, so every line is scanned O(1) times however many
    assignments precede it.
    """

    def __init__(self, view: str) -> None:
        self._view = view
        self._string_range = (0, -1)
        self._string_answer = False
        self._indent_range = (0, -1)
        self._indent_answer = -1
        self._current_line = -1
        self._current_indent = 0

    def _next_line(self, pos: int, *, skip_comments: bool) -> tuple[int, int, str]:
        """Return ``(start, end, stripped_body)`` of the next significant line."""
        view = self._view
        n = len(view)
        while pos < n:
            nl = view.find("\n", pos)
            end = n if nl < 0 else nl
            body = view[pos + 1 : end] if view[pos] in "+-" else view[pos:end]
            stripped = body.strip()
            if stripped and not (skip_comments and stripped.startswith(("#", "//"))):
                return pos, end, stripped
            pos = end + 1
        return n, n, ""

    def continues_string(self, line_end: int) -> bool:
        """Return True if the next code line starts with a string or concat operator."""
        pos = line_end + 1
        low, high = self._string_range
        if not low <= pos <= high:
            start, _, body = self._next_line(pos, skip_comments=True)
            self._string_range = (pos, start)
            self._string_answer = _NEXT_LINE_STR_CONT_RE.match(body) is not None
        return self._string_answer

    def more_indented(self, line_start: int, line_end: int) -> bool:
        """Return True if the next non-blank line is indented deeper (YAML continuation)."""
        pos = line_end + 1
        low, high = self._indent_range
        if not low <= pos <= high:
            start, end, body = self._next_line(pos, skip_comments=False)
            self._indent_range = (pos, start)
            self._indent_answer = _line_indent_after_diff(self._view, start, end) if body else -1
        if self._current_line != line_start:
            self._current_line = line_start
            self._current_indent = _line_indent_after_diff(self._view, line_start, line_end)
        return self._indent_answer > self._current_indent


def _literal_continues(view: str, after: int, line_end: int, ahead: _LineLookahead) -> bool:
    """Return True if a literal whose closing quote ends at ``after`` is joined to more text.

    Looks only at what follows the closing quote, never at the literal itself: a
    redaction marker always contains ``]``, which says nothing about where the value ends.
    """
    pos = _skip_ws(view, after)
    if pos >= line_end or view[pos] in "\r#" or view.startswith("//", pos):
        return ahead.continues_string(line_end)
    return _NEXT_LINE_STR_CONT_RE.match(view, pos) is not None


def _redacted_value_continues(
    view: str, start: int, line_start: int, line_end: int, ahead: _LineLookahead
) -> bool:
    """Return True if an already-redacted value may have an unredacted tail on later lines."""
    match = _REDACTED_VALUE_RE.match(view, start, line_end)
    if match is None:
        return False
    opening, closing = match.groups()
    if opening and closing != opening:
        # Unterminated string: anything that follows may still be part of the value.
        return line_end < len(view)
    if closing:
        return _literal_continues(view, match.end(), line_end, ahead)
    return not view[match.end() : line_end].strip() and ahead.more_indented(line_start, line_end)


def _scrubbed_assignment_continues(view: str) -> bool:
    """Return True if a wholly scrubbed ``password = ...`` assignment has a string tail."""
    ahead = _LineLookahead(view)
    n = len(view)
    line_end = -1
    pos = view.find(_SCRUBBED_ASSIGNMENT_TAG)
    while pos >= 0:
        after = pos + len(_SCRUBBED_ASSIGNMENT_TAG)
        if after > line_end:
            nl = view.find("\n", after)
            line_end = n if nl < 0 else nl
        if _literal_continues(view, after, line_end, ahead):
            return True
        pos = view.find(_SCRUBBED_ASSIGNMENT_TAG, after)
    return False


def _is_bounded_single_line_quoted(
    view: str, start: int, line_end: int, key_quote: str | None, ahead: _LineLookahead
) -> tuple[bool, int]:
    """Check if ``view[start:line_end]`` is a provably single-line bounded quoted string.

    Returns ``(is_bounded, closing_quote_index)``. Rejects triple quotes,
    backslash escapes inside the string, trailing tokens/operators, and
    implicit Python multiline string concatenation at any indentation.
    """
    if start >= line_end or view[start] not in ("'", '"'):
        return False, -1
    q = view[start]
    # Reject triple-quoted strings (""" or ''').
    if view.startswith(q * 3, start):
        return False, -1
    limit = min(line_end, start + _MAX_INLINE_QUOTED_LEN)
    closing = view.find(q, start + 1, limit)
    if closing < 0:
        return False, -1
    # Fail closed if the string contains backslashes or another quote on the same line.
    if "\\" in view[start + 1 : closing]:
        return False, -1
    tail_end = line_end
    if tail_end > closing + 1 and view[tail_end - 1] == "\r":
        tail_end -= 1
    if _AFTER_QUOTED_EOL_RE.match(view, closing + 1, tail_end) is not None:
        if _literal_continues(view, closing + 1, line_end, ahead):
            return False, -1
        return True, closing
    if (
        key_quote
        and _AFTER_QUOTED_JSON_NEXT_RE.match(view, closing + 1, min(tail_end, closing + 160))
        is not None
    ):
        return True, closing
    return False, -1


def _is_url_query_assignment(
    view: str, match: re.Match[str], line_start: int, line_end: int
) -> tuple[bool, int]:
    """Check if an ``=`` assignment is a bounded URL query parameter value."""
    if match.group(3) != "=" or match.group(2) is not None:
        return False, -1
    key_start = match.start(1)
    lookback = view[max(line_start, key_start - 120) : key_start]
    if "?" not in lookback:
        return False, -1
    start = match.end()
    limit = min(line_end, start + _MAX_INLINE_SCALAR_LEN)
    cut = start
    while cut < limit and view[cut] not in "& \t\r\"'`()[]{}<>#\\":
        cut += 1
    if cut == start:
        return False, -1
    if cut < line_end and view[cut] not in ("&", " ", "\t", "\r"):
        return False, -1
    return True, cut


def _classify_assignment(
    text: str,
    view: str,
    match: re.Match[str],
    key_class: KeyClass,
    *,
    line_start: int,
    line_end: int,
    has_truncation_marker: bool,
    ahead: _LineLookahead,
) -> Literal["safe", "inline", "whole_field"]:
    key, quote, op = match.groups()
    start = match.end()
    if start >= len(view):
        return "safe"

    # Newline immediately after ':' or '=' (YAML block / wrapped JSON).
    if view[start] in "\r\n":
        if view[start:].strip() == "":
            return "safe"
        return "whole_field"

    rem_len = line_end - start
    probe_end = min(line_end, start + 160)
    key_start = match.start(1)

    # Already-redacted value in JSON or URL query (O(1) bounded window, no slicing).
    if (quote and _ALREADY_REDACTED_JSON_NEXT_RE.match(view, start, probe_end)) or (
        _ALREADY_REDACTED_QUERY_NEXT_RE.match(view, start, probe_end)
    ):
        return "safe"

    # $PWD=. anywhere on a line (including mid-command like
    # `RUSTFLAGS="--remap-path-prefix=$PWD=." cargo test`, regardless of line length).
    if (
        key == "PWD"
        and op == "="
        and key_start > 0
        and view[key_start - 1] == "$"
        and view[start] == "."
        and (start + 1 >= line_end or view[start + 1] in " \t\r\"',;)]}\\")
    ):
        return "safe"

    # Exact safe scalar constant on ambiguous keys inside structured JSON/code
    # regardless of total line length (e.g. `{"secret":true,"x":1}` or
    # `[{"secret":true},{"a":1}]` on a >256-char line; still rejects `secret: true,CANARY`).
    if (
        key_class == "ambiguous"
        and op == ":"
        and _SAFE_CONST_STRUCT_NEXT_RE.match(view, start, probe_end) is not None
    ):
        return "safe"

    # Short full-line exemptions (strictly O(1) bounded to <= _MAX_EXEMPT_REST_LEN).
    if rem_len <= _MAX_EXEMPT_REST_LEN:
        rest_clean = view[start:line_end].rstrip("\r")

        if _ALREADY_REDACTED_EOL_RE.fullmatch(rest_clean):
            if _redacted_value_continues(view, start, line_start, line_end, ahead):
                return "whole_field"
            return "safe"

        # Read-only environment lookup without a literal secret default
        # (e.g. `api_key = os.environ["OPENAI_API_KEY"]`).
        if op in ("=", ":=", ":") and _SAFE_ENV_LOOKUP_RE.fullmatch(rest_clean) is not None:
            return "safe"

        # FlashProve clipped tensor metadata (`"s":[1,2],"secret":f\n`).
        if (
            key == "secret"
            and quote == '"'
            and op == ":"
            and rest_clean == "f"
            and line_end < len(view)
            and _FLASHPROVE_TENSOR_PREFIX_RE.search(view[max(0, key_start - 64) : key_start])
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

        # Exact safe constant on ambiguous keys (e.g., `let token = 5;`, `"secret":true`).
        if key_class == "ambiguous" and _SAFE_CONST_EOL_RE.fullmatch(rest_clean):
            return "safe"

        # Strict full-line type annotation (`secret: [u8; 32],`, `def tokenize(token: str): return token.strip()`).
        if not quote and op == ":" and _is_safe_type_annotation(rest_clean):
            return "safe"

        # Strict full-line code expression on bare ambiguous keys.
        if key_class == "ambiguous" and _is_safe_ambiguous_code_expr(
            view, match, key, quote, op, rest_clean
        ):
            return "safe"

    # Everything below is a credential assignment. Fail closed to whole_field
    # unless the value has a provably single-line bounded extent.
    if view != text or has_truncation_marker:
        return "whole_field"

    if ahead.more_indented(line_start, line_end):
        return "whole_field"

    # Provably bounded shape 1: single-line quoted scalar (no triple quotes/escapes/trailing expr).
    is_quoted, _ = _is_bounded_single_line_quoted(view, start, line_end, quote, ahead)
    if is_quoted:
        return "inline"

    # Provably bounded shape 2: URL query parameter (`?token=X&other=Y`).
    is_query, _ = _is_url_query_assignment(view, match, line_start, line_end)
    if is_query:
        return "inline"

    # Provably bounded shape 3: single simple unquoted scalar to EOL.
    if rem_len <= _MAX_INLINE_SCALAR_LEN:
        rest_clean = view[start:line_end].rstrip("\r")
        if _SIMPLE_SCALAR_VALUE_RE.fullmatch(rest_clean):
            return "inline"

    return "whole_field"


def _find_url_cred_spans(text: str) -> list[tuple[int, int]]:
    """Linear-time URL userinfo finder (unbounded length, handles '@' in passwords)."""
    if "://" not in text or "@" not in text:
        return []
    spans: list[tuple[int, int]] = []
    pos = 0
    n = len(text)
    while True:
        idx = text.find("://", pos)
        if idx < 0:
            break
        s = idx - 1
        limit = max(0, idx - 32)
        while s >= limit and text[s] in _SCHEME_CHARS:
            s -= 1
        raw_start = s + 1
        scheme_start = raw_start
        while scheme_start < idx and text[scheme_start] in "+-.":
            scheme_start += 1
        valid_scheme = (
            scheme_start < idx
            and text[scheme_start].isascii()
            and text[scheme_start].isalpha()
            and (raw_start == 0 or text[raw_start - 1] not in _SCHEME_CHARS)
        )
        auth_start = idx + 3
        auth_end = auth_start
        while auth_end < n and text[auth_end] not in _URL_AUTHORITY_STOP:
            auth_end += 1
        if valid_scheme and auth_end > auth_start:
            at = text.rfind("@", auth_start, auth_end)
            if at > auth_start:
                userinfo = text[auth_start:at]
                if not _REDACTED_TAG_RE.fullmatch(userinfo):
                    spans.append((auth_start, at))
        pos = max(auth_end, idx + 3)
    return spans


def _scan_auth_headers(
    text: str,
) -> tuple[Literal["none", "inline", "whole_field"], list[tuple[int, int]]]:
    """Detect and locate HTTP Authorization headers; fail closed when extent is uncertain."""
    if "authorization" not in text.lower() or ":" not in text:
        return "none", []
    spans: list[tuple[int, int]] = []
    n = len(text)
    ahead = _LineLookahead(text)
    line_start = 0
    line_end = -1
    for match in _AUTH_HEADER_START_RE.finditer(text):
        val_start = _skip_ws(text, match.end())
        if val_start >= n:
            continue
        if text[val_start] in "\r\n":
            nl_end = val_start + 1
            if nl_end < n and text[val_start] == "\r" and text[nl_end] == "\n":
                nl_end += 1
            if nl_end < n and text[nl_end:].strip():
                return "whole_field", []
            continue

        if val_start > line_end:
            line_start = max(text.rfind("\n", line_end + 1, match.end()), line_end) + 1
            nl = text.find("\n", val_start)
            line_end = n if nl < 0 else nl
        clean_end = (
            line_end - 1 if line_end > val_start and text[line_end - 1] == "\r" else line_end
        )
        probe_end = min(clean_end, val_start + 160)

        if _AUTH_ALREADY_REDACTED_JSON_NEXT_RE.match(text, val_start, probe_end):
            continue
        if clean_end - val_start <= _MAX_EXEMPT_REST_LEN:
            val_clean = text[val_start:clean_end]
            if _AUTH_ALREADY_REDACTED_EOL_RE.fullmatch(val_clean):
                if _redacted_value_continues(text, val_start, line_start, line_end, ahead):
                    return "whole_field", []
                continue

        # Folded continuation line (including after a col-0 diff +/- prefix),
        # or bare scheme keyword whose token sits on the next line.
        next_line_pos = line_end + 1
        if next_line_pos < n and text[next_line_pos] in "+-":
            next_line_pos += 1
        if (next_line_pos < n and text[next_line_pos] in " \t") or (
            _AUTH_SCHEME_ONLY_RE.match(text, val_start, clean_end) is not None
        ):
            return "whole_field", []

        # Allow inline masking ONLY for a provably single-line simple token or quoted string.
        is_quoted, closing = _is_bounded_single_line_quoted(text, val_start, line_end, '"', ahead)
        if is_quoted:
            spans.append((val_start + 1, closing))
            continue
        if (
            clean_end - val_start <= _MAX_INLINE_SCALAR_LEN
            and _AUTH_SIMPLE_SINGLE_LINE_RE.fullmatch(text[val_start:clean_end])
        ):
            spans.append((val_start, clean_end))
            continue

        # Multi-parameter headers (Digest, AWS4-HMAC-SHA256, OAuth, etc.) or
        # anything with uncertain boundaries fail closed to whole-field redaction.
        return "whole_field", []

    return ("inline", spans) if spans else ("none", [])


def _extract_cli_value_span(
    text: str, val_start: int, line_end: int
) -> tuple[Literal["empty", "redacted", "inline", "whole_field"], int, int]:
    """Consume a full shell word immediately following a CLI credential flag."""
    if val_start >= line_end:
        return "empty", val_start, val_start
    clean_end = line_end - 1 if line_end > val_start and text[line_end - 1] == "\r" else line_end
    if val_start >= clean_end:
        return "empty", val_start, val_start

    first_ch = text[val_start]
    if first_ch in "\\`":
        return "whole_field", val_start, clean_end
    if first_ch in " \t;|&)":
        return "empty", val_start, val_start

    limit = min(clean_end, val_start + _MAX_INLINE_QUOTED_LEN)
    pos = val_start
    has_quotes = False
    while pos < limit:
        ch = text[pos]
        if ch in ("'", '"'):
            has_quotes = True
            closing = text.find(ch, pos + 1, limit)
            if closing < 0:
                return "whole_field", val_start, clean_end
            inner = text[pos + 1 : closing]
            if "\\" in inner or (ch == '"' and ("$(" in inner or "`" in inner)):
                return "whole_field", val_start, clean_end
            pos = closing + 1
            continue
        if ch in " \t;|&)":
            break
        if ch in "\\`" or text.startswith("$(", pos) or text.startswith("<<", pos):
            return "whole_field", val_start, clean_end
        pos += 1
    else:
        if pos < clean_end and text[pos] not in " \t;|&)":
            return "whole_field", val_start, clean_end

    if pos == val_start:
        return "empty", val_start, val_start

    word = text[val_start:pos]
    unquoted = word
    if (
        has_quotes
        and len(word) >= 2
        and word[0] in ("'", '"')
        and word[-1] == word[0]
        and word.find(word[0], 1, len(word) - 1) < 0
    ):
        unquoted = word[1:-1]
    if _REDACTED_TAG_RE.fullmatch(unquoted):
        return "redacted", val_start, pos
    return "inline", val_start, pos


def _iter_shell_segments(text: str) -> list[tuple[int, int]]:
    """Split ``text`` into non-empty shell command segments in a single O(N) pass.

    Backslash-newline continuations (including optional trailing horizontal
    whitespace / ``\\r`` before ``\\n``) stay in the same segment.
    """
    n = len(text)
    segments: list[tuple[int, int]] = []
    seg_start = 0
    prev_sep_end = 0
    for m in _SHELL_CMD_SEP_RE.finditer(text):
        pos = m.start()
        if text[pos] == "\n":
            # Check backwards across optional \r / spaces / tabs since the prior separator.
            back = pos - 1
            while back >= prev_sep_end and text[back] in " \t\r":
                back -= 1
            if back >= prev_sep_end and text[back] == "\\":
                prev_sep_end = pos + 1
                continue
        if pos > seg_start:
            segments.append((seg_start, pos))
        seg_start = m.end()
        prev_sep_end = seg_start
    if seg_start < n:
        segments.append((seg_start, n))
    return segments


def _segment_command_name(text: str, seg_start: int, seg_end: int) -> str:
    """Return the lowercase basename of the shell command starting a segment in O(1)."""
    pos = seg_start
    if pos < seg_end and text[pos] in "+-" and (pos == 0 or text[pos - 1] == "\n"):
        pos += 1
    head = text[pos : min(seg_end, pos + 256)].lstrip(" \t(")
    if not head:
        return ""
    parts = head.split(None, 8)
    for tok in parts:
        clean = tok.strip("\"'")
        if "=" in clean and not clean.startswith("-"):
            continue
        return clean.rsplit("/", 1)[-1].lower()
    return ""


def _scan_cli_flags(
    text: str,
) -> tuple[Literal["none", "inline", "whole_field"], list[tuple[int, int]]]:
    """Detect and locate CLI credential flag values in strictly linear O(N) time."""
    if "-" not in text:
        return "none", []
    spans: list[tuple[int, int]] = []
    n = len(text)

    # 1. Named flags (-/-- with hyphens, underscores, or camelCase) classified via
    # classify_credential_key so CLI flags share exact parity with key detection.
    cur_line_start = 0
    cur_line_end = -1
    for m in _CLI_NAMED_FLAG_RE.finditer(text):
        flag_text = m.group(1)
        flag_name = m.group(2)
        key_class = classify_credential_key(flag_name)
        if key_class == "none":
            continue
        val_start = m.end()
        if val_start > cur_line_end:
            cur_line_start = max(text.rfind("\n", cur_line_end + 1, m.start()), cur_line_end) + 1
            nl = text.find("\n", val_start)
            cur_line_end = n if nl < 0 else nl
        # Skip boolean/next-flag pattern like `--token --help` when no '=' was used.
        if "=" not in flag_text and val_start < cur_line_end:
            if text[val_start] == "-":
                continue
            # Do not treat an assignment operator (`-api_key = "secret"`) as a CLI
            # value: let _ASSIGN_RE handle column-0 diff-removed assignments and fail
            # closed on `--flag = value`.
            if text[val_start] in ("=", ":") and (
                val_start + 1 >= cur_line_end or text[val_start + 1] in " \t=:"
            ):
                if not flag_text.startswith("--") and m.start() == cur_line_start:
                    continue
                return "whole_field", []
        kind, s, e = _extract_cli_value_span(text, val_start, cur_line_end)
        if kind in ("empty", "redacted"):
            continue
        if kind == "whole_field":
            return "whole_field", []
        # Allow safe scalar constants on ambiguous bare flags (`--token 0`, `--secret false`).
        if key_class == "ambiguous" and _SAFE_CONST_EOL_RE.fullmatch(text[s:e]):
            continue
        spans.append((s, e))

    lower_text = text.lower()
    want_curl = "curl" in lower_text and "-" in text
    want_user = ("--user" in text or "-u" in text) and ":" in text
    want_short_pass = any(
        t in lower_text for t in ("mysql", "mariadb", "sshpass", "redis-cli")
    ) and ("-p" in text or "-a" in text)

    if want_curl or want_user or want_short_pass:
        segments = _iter_shell_segments(text)

        # 2. `curl ... -u / --user` across each command segment (single O(N) scan
        # from the first `curl` in each segment).
        if want_curl:
            for seg_start, seg_end in segments:
                cm = _CLI_CURL_CMD_RE.search(text, seg_start, seg_end)
                if cm is None:
                    continue
                seg_line_end = -1
                for um in _CLI_CURL_USER_FLAG_RE.finditer(text, cm.end(), seg_end):
                    val_start = um.end()
                    if val_start > seg_line_end:
                        nl = text.find("\n", val_start, seg_end)
                        seg_line_end = seg_end if nl < 0 else nl
                    kind, s, e = _extract_cli_value_span(text, val_start, seg_line_end)
                    if kind in ("empty", "redacted"):
                        continue
                    if kind == "whole_field":
                        return "whole_field", []
                    spans.append((s, e))

        # 3. Standalone `--user user:pass` or non-benign `-u user:pass` (command name
        # computed at most once per segment in O(1)).
        if want_user:
            for seg_start, seg_end in segments:
                seg_cmd: str | None = None
                seg_line_end = -1
                for um in _CLI_USER_FLAG_RE.finditer(text, seg_start, seg_end):
                    if not um.group(0).startswith("--user"):
                        if seg_cmd is None:
                            seg_cmd = _segment_command_name(text, seg_start, seg_end)
                        if seg_cmd in _NON_AUTH_DASH_U_COMMANDS:
                            continue
                    val_start = um.end()
                    if val_start > seg_line_end:
                        nl = text.find("\n", val_start, seg_end)
                        seg_line_end = seg_end if nl < 0 else nl
                    kind, s, e = _extract_cli_value_span(text, val_start, seg_line_end)
                    if kind in ("empty", "redacted"):
                        continue
                    if kind == "whole_field":
                        return "whole_field", []
                    if ":" in text[s:e]:
                        spans.append((s, e))

        # 4. Tool-specific short password flags (`mysql -pSECRET`, `sshpass -p SECRET`,
        # `redis-cli -a SECRET`). Each tool kind is scanned at most once per segment.
        if want_short_pass:
            for seg_start, seg_end in segments:
                seen_kinds: set[str] = set()
                for tm in _CLI_TOOL_SHORT_PASS_RE.finditer(text, seg_start, seg_end):
                    tool = tm.group(1).lower()
                    tool_kind = (
                        "redis"
                        if tool == "redis-cli"
                        else ("sshpass" if tool == "sshpass" else "mysql")
                    )
                    if tool_kind in seen_kinds:
                        continue
                    seen_kinds.add(tool_kind)
                    flag_re = (
                        _CLI_REDIS_A_RE
                        if tool_kind == "redis"
                        else (_CLI_SSHPASS_P_RE if tool_kind == "sshpass" else _CLI_MYSQL_P_RE)
                    )
                    seg_line_end = -1
                    for fm in flag_re.finditer(text, tm.end(), seg_end):
                        val_start = fm.end()
                        if val_start > seg_line_end:
                            nl = text.find("\n", val_start, seg_end)
                            seg_line_end = seg_end if nl < 0 else nl
                        kind, s, e = _extract_cli_value_span(text, val_start, seg_line_end)
                        if kind in ("empty", "redacted"):
                            continue
                        if kind == "whole_field":
                            return "whole_field", []
                        spans.append((s, e))
                    if len(seen_kinds) == 3:
                        break

    if not spans:
        return "none", []
    # Merge overlapping spans in order.
    spans.sort()
    merged: list[tuple[int, int]] = []
    for s, e in spans:
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return "inline", merged


def _merge_spans(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    spans.sort()
    merged: list[tuple[int, int]] = []
    for s, e in spans:
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return merged


def _resolve_assign_key_class(view: str, match: re.Match[str], line_start: int) -> KeyClass:
    """Classify an assignment key, including space-separated prose pairs like ``API key:``."""
    key = match.group(1)
    kc = classify_credential_key(key)
    if kc != "none":
        return kc
    norm_key = _PLURAL_TO_SINGULAR.get(key.lower(), key.lower())
    if norm_key not in _PROSE_PAIR_SECOND_WORDS:
        return "none"
    pos = match.start(1)
    if pos <= line_start:
        return "none"
    ws_end = pos
    while pos > line_start and view[pos - 1] in " \t":
        pos -= 1
    if pos == ws_end or pos <= line_start:
        return "none"
    word_end = pos
    limit = max(line_start, word_end - 32)
    while pos > limit and (view[pos - 1].isalnum() or view[pos - 1] in "_-"):
        pos -= 1
    if pos == word_end:
        return "none"
    prev_word = view[pos:word_end].lower()
    prev_norm = _PLURAL_TO_SINGULAR.get(prev_word, prev_word)
    if (prev_norm, norm_key) in _STRONG_TOKEN_PAIRS:
        return "strong"
    return "none"


def _scan_quoted_literal_span(
    text: str, val_start: int, *, line_end: int
) -> tuple[Literal["none", "empty", "redacted", "inline", "whole_field"], int, int, int]:
    """Inspect a quoted string literal starting at ``val_start`` (with optional Python prefix).

    Returns ``(kind, inner_start, inner_end, after_closing_quote)``.
    """
    n = len(text)
    if val_start >= n:
        return "none", val_start, val_start, val_start
    q_pos = val_start
    prefix = ""
    if text[q_pos] not in ("'", '"'):
        pm = _STR_PREFIX_RE.match(text, q_pos)
        if pm is None:
            return "none", val_start, val_start, val_start
        prefix = pm.group(0).lower()
        q_pos = pm.end()
    q = text[q_pos]
    if text.startswith(q * 3, q_pos):
        return "whole_field", q_pos, line_end, line_end
    limit = min(line_end, q_pos + _MAX_INLINE_QUOTED_LEN)
    closing = text.find(q, q_pos + 1, limit)
    if closing < 0:
        return "whole_field", q_pos, line_end, line_end
    inner = text[q_pos + 1 : closing]
    if "\\" in inner or ("f" in prefix and "{" in inner):
        return "whole_field", q_pos, closing, closing + 1
    if not inner:
        return "empty", q_pos + 1, closing, closing + 1
    if _REDACTED_TAG_RE.fullmatch(inner):
        return "redacted", q_pos + 1, closing, closing + 1
    return "inline", q_pos + 1, closing, closing + 1


def _scan_call_and_tuple_secrets(
    text: str,
) -> tuple[Literal["none", "inline", "whole_field"], list[tuple[int, int]]]:
    """Detect literal secrets in env/dict calls and 2-element tuples/lists in O(N) time.

    Catches ``os.getenv("API_KEY", "<val>")``, ``os.environ.setdefault("API_KEY", "<val>")``,
    ``dict.get("api_key", "<val>")``, ``("api_key", "<val>")``, ``["api_key", "<val>"]``,
    and env lookups with a fallback operator (``os.getenv("API_KEY") or "<val>"``).
    """
    if "'" not in text and '"' not in text:
        return "none", []
    n = len(text)
    spans: list[tuple[int, int]] = []
    ahead = _LineLookahead(text)

    # 1. Env / dict lookup calls with literal fallback or set value.
    cur_line_end = -1
    for m in _CALL_CRED_ARG_RE.finditer(text):
        if classify_credential_key(m.group(2)) == "none":
            continue
        val_start = m.end()
        if val_start > cur_line_end:
            nl = text.find("\n", val_start)
            cur_line_end = n if nl < 0 else nl
        kind, s, e, after = _scan_quoted_literal_span(text, val_start, line_end=cur_line_end)
        if kind == "none":
            continue
        if kind in ("empty", "redacted"):
            if _literal_continues(text, after, cur_line_end, ahead):
                return "whole_field", []
            continue
        if kind == "whole_field":
            return "whole_field", []
        # Ensure the literal ends cleanly at `)` or `,` (not string concat `+` / implicit concat).
        probe = after
        while probe < n and text[probe] in " \t\r\n" and probe - after < 32:
            probe += 1
        if probe >= n or text[probe] not in "),":
            return "whole_field", []
        spans.append((s, e))

    # 2. 2-element credential tuple/list literals: `("api_key", "<val>")`, `["api_key", "<val>"]`.
    ahead = _LineLookahead(text)
    cur_line_end = -1
    for m in _TUPLE_CRED_PAIR_RE.finditer(text):
        if classify_credential_key(m.group(3)) == "none":
            continue
        close_br = ")" if m.group(1) == "(" else "]"
        val_start = m.end()
        if val_start > cur_line_end:
            nl = text.find("\n", val_start)
            cur_line_end = n if nl < 0 else nl
        kind, s, e, after = _scan_quoted_literal_span(text, val_start, line_end=cur_line_end)
        if kind == "none":
            continue
        if kind == "whole_field" or _literal_continues(text, after, cur_line_end, ahead):
            return "whole_field", []
        if kind in ("empty", "redacted"):
            continue
        # Confirm it is a 2-element pair (optional trailing comma before closing bracket),
        # so 3+ element field-name tuples like `("api_key", "base_url", "model")` are spared.
        probe = after
        while probe < n and text[probe] in " \t\r\n" and probe - after < 32:
            probe += 1
        if probe < n and text[probe] == ",":
            probe += 1
            while probe < n and text[probe] in " \t\r\n" and probe - after < 48:
                probe += 1
            if probe < n and text[probe] == close_br:
                spans.append((s, e))
            continue
        if probe < n and text[probe] == close_br:
            spans.append((s, e))

    # 3. Env lookup with a literal fallback: `os.getenv("API_KEY") or "<val>"`.
    ahead = _LineLookahead(text)
    cur_line_end = -1
    for m in _ENV_FALLBACK_RE.finditer(text):
        name = m.group("call") or m.group("item") or m.group("attr") or m.group("key")
        if classify_credential_key(name) == "none":
            continue
        val_start = m.end()
        if val_start > cur_line_end:
            nl = text.find("\n", val_start)
            cur_line_end = n if nl < 0 else nl
        kind, s, e, after = _scan_quoted_literal_span(text, val_start, line_end=cur_line_end)
        if kind == "none":
            continue
        if kind == "whole_field" or _literal_continues(text, after, cur_line_end, ahead):
            return "whole_field", []
        if kind == "inline":
            spans.append((s, e))

    if not spans:
        return "none", []
    return "inline", _merge_spans(spans)


def _scan_netrc_secrets(
    text: str,
) -> tuple[Literal["none", "inline", "whole_field"], list[tuple[int, int]]]:
    """Detect single-line and multiline ``.netrc`` password entries in linear O(N) time."""
    lower = text.lower()
    if "password" not in lower or not (
        "machine" in lower or "login" in lower or "default" in lower
    ):
        return "none", []
    n = len(text)
    spans: list[tuple[int, int]] = []
    pos = 0
    in_entry = False
    while pos < n:
        nl = text.find("\n", pos)
        line_end = n if nl < 0 else nl
        raw_line = text[pos:line_end].rstrip("\r")
        offset = pos
        if raw_line and raw_line[0] in "+-":
            raw_line = raw_line[1:]
            offset += 1
        stripped = raw_line.lstrip(" \t")
        lead_ws = len(raw_line) - len(stripped)
        content_start = offset + lead_ws
        # Find the first context marker just once, not once per password on the line.
        marker = _NETRC_INLINE_CTX_RE.search(stripped)
        if marker is not None:
            in_entry = True
        if in_entry:
            for pm in _NETRC_PASSWORD_RE.finditer(text, content_start, line_end):
                if pm.start() != content_start and marker is None:
                    continue
                kind, s, e = _extract_cli_value_span(text, pm.end(), line_end)
                if kind in ("empty", "redacted"):
                    continue
                if kind == "whole_field":
                    return "whole_field", []
                spans.append((s, e))
        pos = line_end + 1
    if not spans:
        return "none", []
    return "inline", _merge_spans(spans)


def _fish_set_has_assign_flags(flags_str: str) -> bool:
    """Return True if fish ``set`` flags export/assign rather than erase/query/show."""
    has_assign_scope = False
    for tok in flags_str.split():
        if tok in ("--erase", "--query", "--show"):
            return False
        if tok in ("--export", "--global", "--universal", "--local", "--function"):
            has_assign_scope = True
            continue
        if tok.startswith("-") and not tok.startswith("--"):
            letters = tok[1:]
            if any(ch in letters for ch in "eqS"):
                return False
            if any(ch in letters for ch in "xgUlf"):
                has_assign_scope = True
    return has_assign_scope


def _scan_shell_export_secrets(
    text: str,
) -> tuple[Literal["none", "inline", "whole_field"], list[tuple[int, int]]]:
    """Detect fish ``set -x VAR VAL`` and csh ``setenv VAR VAL`` secrets in O(N) time."""
    lower = text.lower()
    if "set" not in lower:
        return "none", []
    n = len(text)
    spans: list[tuple[int, int]] = []

    def _collect(pattern: re.Pattern[str], *, check_fish_flags: bool) -> bool:
        cur_line_end = -1
        for m in pattern.finditer(text):
            if check_fish_flags:
                if not _fish_set_has_assign_flags(m.group(1)):
                    continue
                var_name = m.group(2)
            else:
                var_name = m.group(1)
            key_class = classify_credential_key(var_name)
            if key_class == "none":
                continue
            val_start = m.end()
            if val_start > cur_line_end:
                nl = text.find("\n", val_start)
                cur_line_end = n if nl < 0 else nl
            kind, s, e = _extract_cli_value_span(text, val_start, cur_line_end)
            if kind in ("empty", "redacted"):
                continue
            if kind == "whole_field":
                return False
            if key_class == "ambiguous" and _SAFE_CONST_EOL_RE.fullmatch(text[s:e]):
                continue
            # Fail closed if additional non-comment list tokens follow on the same line.
            after = _skip_ws(text, e)
            if after < cur_line_end and text[after] not in ";|&#\r":
                return False
            spans.append((s, e))
        return True

    if not _collect(_FISH_SET_RE, check_fish_flags=True):
        return "whole_field", []
    if "setenv" in lower and not _collect(_SETENV_RE, check_fish_flags=False):
        return "whole_field", []

    if not spans:
        return "none", []
    return "inline", _merge_spans(spans)


def _scan_xml_secrets(
    text: str,
) -> tuple[Literal["none", "inline", "whole_field"], list[tuple[int, int]]]:
    """Detect secrets inside matching XML credential elements in strictly O(N) time.

    Requires a matching closing tag ``</tag>`` so Rust/C++/TS generics like
    ``Option<Token>`` or ``Arc<Secret>`` are never false-matched.
    """
    if "</" not in text:
        return "none", []
    closes_by_tag: dict[str, list[int]] = {}
    for cm in _XML_CLOSE_TAG_RE.finditer(text):
        full_tag = cm.group(1)
        local_name = full_tag.rsplit(":", 1)[-1]
        if classify_credential_key(local_name) == "none":
            continue
        closes_by_tag.setdefault(full_tag.lower(), []).append(cm.start())
    if not closes_by_tag:
        return "none", []

    cursors: dict[str, int] = {k: 0 for k in closes_by_tag}
    spans: list[tuple[int, int]] = []
    for om in _XML_OPEN_TAG_RE.finditer(text):
        if om.group(0).endswith("/>"):
            continue
        tag_key = om.group(1).lower()
        close_list = closes_by_tag.get(tag_key)
        if close_list is None:
            continue
        cur = cursors[tag_key]
        val_start = om.end()
        while cur < len(close_list) and close_list[cur] < val_start:
            cur += 1
        cursors[tag_key] = cur
        if cur >= len(close_list):
            continue
        close_start = close_list[cur]
        if close_start - val_start > _MAX_INLINE_QUOTED_LEN:
            return "whole_field", []
        inner = text[val_start:close_start]
        inner_stripped = inner.strip()
        if not inner_stripped or _REDACTED_TAG_RE.fullmatch(inner_stripped):
            continue
        local_name = om.group(1).rsplit(":", 1)[-1]
        if classify_credential_key(local_name) == "ambiguous" and _SAFE_CONST_EOL_RE.fullmatch(
            inner_stripped
        ):
            continue
        if "\n" in inner or "\r" in inner or "<" in inner:
            return "whole_field", []
        spans.append((val_start, close_start))

    if not spans:
        return "none", []
    return "inline", _merge_spans(spans)


def _replace_spans(text: str, spans: Sequence[tuple[int, int]]) -> str:
    if not spans:
        return text
    parts: list[str] = []
    offset = 0
    for start, end in spans:
        if start < offset:
            continue
        parts.extend((text[offset:start], REDACTED))
        offset = end
    parts.append(text[offset:])
    return "".join(parts)


def _clean_extras(extra_secrets: Sequence[str]) -> tuple[str, ...]:
    return tuple(sorted({s for s in extra_secrets if s and s.strip()}, key=len, reverse=True))


def _matches_extra(text: str, extras: tuple[str, ...]) -> bool:
    if not extras:
        return False
    stripped = _REDACTED_TAG_RE.sub("", text)
    return any(secret in stripped for secret in extras)


def _has_truncation_split_secret(view: str) -> bool:
    if "...[truncated " not in view or "[REDACTED" not in view:
        return False
    last_trunc = view.rfind("...[truncated ")
    if last_trunc < 0 or _TRUNCATION_MARKER_RE.match(view, last_trunc) is None:
        m = _TRUNCATION_MARKER_RE.search(view)
        if m is None:
            return False
        last_trunc = m.start()
    if _SECRET_REDACTED_TAG_RE.search(view, 0, last_trunc) is not None:
        return True
    # For untagged [REDACTED], inspect a bounded 256-char window immediately
    # before each truncation marker so an author email scrubbed thousands of
    # chars earlier does not falsely blank a truncated source file, while a
    # truncated secret across >64 chars or an intervening line still fails closed.
    for m in _TRUNCATION_MARKER_RE.finditer(view):
        win_start = max(0, m.start() - 256)
        if "[REDACTED]" in view[win_start : m.start()]:
            return True
    return False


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

    # Truncation-split secret marker anywhere before `...[truncated N chars]...`.
    has_trunc = "...[truncated " in view and _TRUNCATION_MARKER_RE.search(view) is not None
    if has_trunc and _has_truncation_split_secret(view):
        return "truncation_split"

    if _SCRUBBED_ASSIGNMENT_TAG in view and _scrubbed_assignment_continues(view):
        return "key_value_leak"

    # PEM private key BEGIN or END markers (including PGP and partial tails).
    if "-----" in view and "private" in view.lower() and _PEM_MARKER_RE.search(view):
        return "pem_marker"

    # Structured provider tokens.
    for triggers, pattern in _PROVIDER_RULES:
        if any(t in view for t in triggers) and pattern.search(view):
            return "provider_prefix"

    # Bearer / Authorization headers.
    lower_view = view.lower()
    if "bearer" in lower_view and _BEARER_RE.search(view):
        return "bearer_header"
    if "authorization" in lower_view and ":" in view:
        auth_kind, _ = _scan_auth_headers(view)
        if auth_kind != "none":
            return "auth_header"

    # URL embedded credentials (user:pass@ or userinfo-only TOKEN@).
    if _find_url_cred_spans(view):
        return "url_userinfo"

    # CLI credential flags.
    cli_kind, _ = _scan_cli_flags(view)
    if cli_kind != "none":
        return "cli_flag"

    # Env/dict lookup defaults and 2-element credential tuples/lists.
    call_kind, _ = _scan_call_and_tuple_secrets(view)
    if call_kind != "none":
        return "key_value_leak"

    # .netrc entries, fish `set -x` / `setenv` exports, and XML credential elements.
    netrc_kind, _ = _scan_netrc_secrets(view)
    if netrc_kind != "none":
        return "key_value_leak"
    shell_kind, _ = _scan_shell_export_secrets(view)
    if shell_kind != "none":
        return "cli_flag"
    xml_kind, _ = _scan_xml_secrets(view)
    if xml_kind != "none":
        return "key_value_leak"

    # Key=value / key:value / subscript credential assignments and multi-word prose
    # pairs like `API key: <value>` (cached line bounds -> O(N)).
    if ":" in view or "=" in view:
        ahead = _LineLookahead(view)
        cur_line_start = 0
        cur_line_end = -1
        n = len(view)
        for match in _ASSIGN_RE.finditer(view):
            start = match.end()
            if start > cur_line_end:
                cur_line_start = (
                    max(view.rfind("\n", cur_line_end + 1, match.start()), cur_line_end) + 1
                )
                nl = view.find("\n", start)
                cur_line_end = n if nl < 0 else nl
            key_class = _resolve_assign_key_class(view, match, cur_line_start)
            if key_class == "none":
                continue
            verdict = _classify_assignment(
                text,
                view,
                match,
                key_class,
                line_start=cur_line_start,
                line_end=cur_line_end,
                has_truncation_marker=has_trunc,
                ahead=ahead,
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
        seq = cast(Sequence[object], value)
        if (
            len(seq) == 2
            and isinstance(seq[0], str)
            and isinstance(seq[1], str)
            and seq[1] != ""
            and seq[1] != REDACTED
            and credential_key(seq[0])
        ):
            return "mapping_key_leak"
        for item in seq:
            reason = detect_in_object(item, extra_secrets)
            if reason is not None:
                return reason
    return None


def _mask_assignments_inline(text: str) -> str:
    view, too_deep = normalize_for_detection(text)
    if too_deep:
        return REDACTED
    has_trunc = "...[truncated " in view and _TRUNCATION_MARKER_RE.search(view) is not None
    if has_trunc and _has_truncation_split_secret(view):
        return REDACTED
    if "-----" in view and "private" in view.lower() and _PEM_MARKER_RE.search(view):
        return REDACTED
    if ":" not in view and "=" not in view:
        return text

    spans: list[tuple[int, int]] = []
    ahead = _LineLookahead(view)
    cur_line_start = 0
    cur_line_end = -1
    n = len(view)
    for match in _ASSIGN_RE.finditer(view):
        # Skip matches already covered by an earlier redacted span BEFORE classifying
        # so repeated keys on one line stay strictly O(N).
        if spans and match.start() < spans[-1][1]:
            continue
        start = match.end()
        if start > cur_line_end:
            cur_line_start = (
                max(view.rfind("\n", cur_line_end + 1, match.start()), cur_line_end) + 1
            )
            nl = view.find("\n", start)
            cur_line_end = n if nl < 0 else nl
        key_class = _resolve_assign_key_class(view, match, cur_line_start)
        if key_class == "none":
            continue
        verdict = _classify_assignment(
            text,
            view,
            match,
            key_class,
            line_start=cur_line_start,
            line_end=cur_line_end,
            has_truncation_marker=has_trunc,
            ahead=ahead,
        )
        if verdict == "safe":
            continue
        if verdict == "whole_field":
            return REDACTED

        quote = match.group(2)
        if quote:
            is_quoted, closing = _is_bounded_single_line_quoted(
                view, start, cur_line_end, quote, ahead
            )
            if is_quoted:
                spans.append((start + 1, closing))
                continue

        is_query, query_end = _is_url_query_assignment(view, match, cur_line_start, cur_line_end)
        if is_query:
            spans.append((start, query_end))
            continue

        spans.append((match.start(1), cur_line_end))

    return _replace_spans(text, spans)


def redact_secrets(text: str, extra_secrets: Sequence[str] = ()) -> str:
    """Deterministically redact credentials, home paths, and emails from ``text``.

    Fail-closed guarantee: ``detect_credential(redact_secrets(text, extras), extras)``
    is always ``None``. When any credential's full extent is uncertain, the
    entire field is redacted to ``[REDACTED]``.
    """
    if not text:
        return text
    extras = _clean_extras(extra_secrets)
    extra_pattern: re.Pattern[str] | None = None
    if extras:
        extra_pattern = re.compile(
            r"\[REDACTED(?::[a-z_]+)?\]|" + "|".join(re.escape(s) for s in extras)
        )

    # Detect on the original text before redacting: if truncation-split or
    # escape-encoded credentials exist, fail closed to whole-field redaction.
    if (
        "...[truncated " in text
        and _TRUNCATION_MARKER_RE.search(text)
        and detect_credential(text, extras) is not None
    ):
        return REDACTED

    view, too_deep = normalize_for_detection(text)
    if too_deep:
        return REDACTED
    if view != text and detect_credential(view, extras) is not None:
        return REDACTED
    # Must run before the loop below collapses scrub_text's tags to plain [REDACTED].
    if _SCRUBBED_ASSIGNMENT_TAG in view and _scrubbed_assignment_continues(view):
        return REDACTED

    current = text
    for _ in range(_MAX_REDACT_PASSES):
        previous = current
        # PEM markers -> whole-field redaction (covers unclosed and END-only tails).
        if "-----" in current and "private" in current.lower() and _PEM_MARKER_RE.search(current):
            return REDACTED

        lower_cur = current.lower()
        if "bearer" in lower_cur:
            bearer_m = _BEARER_RE.search(current)
            if bearer_m is not None:
                if "\n" in bearer_m.group(0) or "\r" in bearer_m.group(0):
                    return REDACTED
                current = _BEARER_RE.sub(REDACTED, current)
                lower_cur = current.lower()

        if "authorization" in lower_cur and ":" in current:
            auth_kind, auth_spans = _scan_auth_headers(current)
            if auth_kind == "whole_field":
                return REDACTED
            if auth_kind == "inline":
                current = _replace_spans(current, auth_spans)

        url_spans = _find_url_cred_spans(current)
        if url_spans:
            current = _replace_spans(current, url_spans)

        cli_kind, cli_spans = _scan_cli_flags(current)
        if cli_kind == "whole_field":
            return REDACTED
        if cli_kind == "inline":
            current = _replace_spans(current, cli_spans)

        call_kind, call_spans = _scan_call_and_tuple_secrets(current)
        if call_kind == "whole_field":
            return REDACTED
        if call_kind == "inline":
            current = _replace_spans(current, call_spans)

        netrc_kind, netrc_spans = _scan_netrc_secrets(current)
        if netrc_kind == "whole_field":
            return REDACTED
        if netrc_kind == "inline":
            current = _replace_spans(current, netrc_spans)

        shell_kind, shell_spans = _scan_shell_export_secrets(current)
        if shell_kind == "whole_field":
            return REDACTED
        if shell_kind == "inline":
            current = _replace_spans(current, shell_spans)

        xml_kind, xml_spans = _scan_xml_secrets(current)
        if xml_kind == "whole_field":
            return REDACTED
        if xml_kind == "inline":
            current = _replace_spans(current, xml_spans)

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
    # remains, fail closed to whole-field redaction.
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

    sys_reason = detect_credential(raw_system, extra_secrets)
    user_reason = detect_credential(raw_user, extra_secrets)

    # Fail closed if:
    # 1. A secret spans the `\n\n` boundary (detected on full prompt, missed on parts), OR
    # 2. The boundary was guessed via partition("\n\n") and sys_part has a secret, OR
    # 3. Even with a supplied split_index, sys_part contains an unterminated/multiline
    #    secret (whole-field redaction) or leaves a dangling secret that combines across
    #    `\n\n` with raw_user (e.g., crafted split_index inside a PGP block or triple-quote).
    if sys_reason is not None:
        if not verified_split:
            return REDACTED, REDACTED, True
        red_sys_inline = redact_secrets(raw_system, extra_secrets)
        if red_sys_inline == REDACTED or (
            user_reason is None
            and detect_credential(red_sys_inline + "\n\n" + raw_user, extra_secrets) is not None
        ):
            return REDACTED, REDACTED, True
    elif whole_reason is not None and user_reason is None:
        return REDACTED, REDACTED, True

    return (
        redact_context_field(raw_system, extra_secrets),
        redact_context_field(raw_user, extra_secrets),
        True,
    )


def refuse_symlinks_in_path(path: Path) -> None:
    """Raise ``ValueError`` if ``path`` or any ancestor component is a symlink."""
    for part in (*reversed(path.parents), path):
        if part.is_symlink():
            raise ValueError(f"refusing symlink path component: {part}")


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
    return _clean_extras(secrets)
