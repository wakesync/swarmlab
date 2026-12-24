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
from collections.abc import Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Final, Literal, cast

from swarmlab.harness.scrub import iter_url_credentials, scrub_pii, url_credential_start

REDACTED: Final[str] = "[REDACTED]"
_REDACTED_TAG_RE: Final[re.Pattern[str]] = re.compile(r"\[REDACTED(?::[a-z_]+)?\]")
# Any tag (even a clipped one) that may stand for a credential. The plain marker is
# excluded because PII tags collapse to it on export, and the harness's own prompt
# hygiene tags never stand for a secret. Unknown names still count. The second branch is
# a tag cut short by any truncation marker (see _TRUNCATION_RE).
_CREDENTIAL_TAG_RE: Final[re.Pattern[str]] = re.compile(
    r"\[REDACTED(?!\]|:(?:email|home_path|private_ip|fence|prompt_delimiter|prompt_label)\])"
    r"|\[R[EDACT]{0,6}\s?(?:\.\.\.)?\s?\[(?:diff )?(?i:truncated)[\]: ]"
)
_MAX_DECODE_PASSES: Final[int] = 8
_MAX_SECRET_FILE_BYTES: Final[int] = 1024 * 1024
_MIN_SECRET_FILE_ENTRY_LEN: Final[int] = 4
_MAX_EXEMPT_REST_LEN: Final[int] = 256
_MAX_INLINE_QUOTED_LEN: Final[int] = 4096
_MAX_FILLER_LEN: Final[int] = 1024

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

# HTTP Authorization header (including col-0 or whitespace-preceded +/- prefixes) with
# any value, on the same line or a later one.
_AUTH_HEADER_RE: Final[re.Pattern[str]] = re.compile(
    r"(?im)(?:^[+-]|(?<=[\s])[+-]|(?<![A-Za-z0-9_-]))Authorization[ \t]*+:\s*+\S"
)

# Signs of URL userinfo: an `@`, or a tag. An older scrubber ran its email rule first, so
# a tag can hide the `@` and the host. Home path and private IP tags cannot.
_URL_MARK_RE: Final[re.Pattern[str]] = re.compile(
    r"@|\[REDACTED(?!:(?:home_path|private_ip)\])(?::[a-z_]{1,64})?\]"
)
# Every bracketed truncation marker written under src/swarmlab: "[truncated]",
# "...[truncated N chars]...", "...[diff truncated]", "... [TRUNCATED]" and
# "[truncated: N bytes total]". The last one (live_agent.truncate_head_tail) runs on text
# that _bounded may already have cut, so it can also clip a "...[truncated N chars]..."
# marker and leave a piece of it on either side.
_TRUNCATION_RE: Final[re.Pattern[str]] = re.compile(
    r"(?i)\s?(?:\.\.\.)?\s?\[(?:diff )?truncated(?: \d+ chars)?\]"
    r"|(?:\s\.{0,3}(?:\[[a-z0-9 ]{0,30}\]?\.{0,3})?)?\s?\[truncated: \d+ bytes total\]"
    r"(?:\s(?:[a-z0-9 .\[]{0,30}\](?=\.\.\.\s)|\.{0,3}(?=\s)))?"
)
# A ``DOMAIN\user:`` login whose backslash reads as an escape (``\root``, ``\nina``), which
# ends the authority early. The domain may not hold a dot, so a URL followed by an escaped
# newline is not mistaken for one. Stopping at the next ``://`` keeps the scan linear.
_BACKSLASH_LOGIN_RE: Final[re.Pattern[str]] = re.compile(
    r"://[A-Za-z0-9_-]{1,64}\\{1,8}[nrtu][A-Za-z0-9._$-]{0,64}:"
    rf"(?:(?!://|{_URL_MARK_RE.pattern})\S)*+(?:{_URL_MARK_RE.pattern})"
)
# A URL cut inside its authority, and the userinfo left on the other side of the cut.
_URL_AUTHORITY_CUT_RE: Final[re.Pattern[str]] = re.compile(r"""://[^/?#"'`<>]*\Z""")
_CUT_USERINFO_TAIL_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:\.\.\.)?\s?[^ \t\r\n@\[]*(?:\[(?!REDACTED)[^ \t\r\n@\[]*)*(?:@|\[REDACTED)"
)
# Text resuming mid-word after a cut and running into a mark. The scheme and username may
# be gone, so the end of a password looks like the end of an email address: blank both.
_CUT_URL_TAIL_RE: Final[re.Pattern[str]] = re.compile(
    rf"(?:\.\.\.)?+\s?+(?:(?!{_URL_MARK_RE.pattern})\S)++(?:{_URL_MARK_RE.pattern})"
)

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

# Env/dict lookup defaults and 2-element credential tuples/lists. Gaps also accept a
# backslash, so a line continuation cannot separate the name from its value.
_CALL_CRED_ARG_RE: Final[re.Pattern[str]] = re.compile(
    r"""(?<![A-Za-z0-9_])(?:getenv|putenv|setenv|setdefault|get)[ \t]*\("""
    r"""[\s\\]{0,32}(["'])([A-Za-z_][A-Za-z0-9_-]{0,63})\1"""
    r"""[\s\\]{0,32},[\s\\]{0,32}(?:default[ \t]*=[ \t]*)?[\s\\(]{0,32}"""
)
_TUPLE_CRED_PAIR_RE: Final[re.Pattern[str]] = re.compile(
    r"""(?<![A-Za-z0-9_])([(\[])[\s\\]{0,32}(["'])([A-Za-z_][A-Za-z0-9_-]{0,63})\2"""
    r"""[\s\\]{0,32},[\s\\(]{0,32}"""
)
# Env lookup followed by a fallback operator: `os.getenv("API_KEY") or "<val>"`,
# `os.environ["API_KEY"] or "<val>"`, `process.env.API_KEY || "<val>"` (also `??`).
_ENV_FALLBACK_RE: Final[re.Pattern[str]] = re.compile(
    r"""(?<![A-Za-z0-9_])(?:"""
    r"""(?:getenv|environ\.get)\([ \t]{0,32}["'](?P<call>[A-Za-z_][A-Za-z0-9_]{0,63})["'][^()\r\n]{0,64}\)"""
    r"""|environ\[["'](?P<item>[A-Za-z_][A-Za-z0-9_]{0,63})["']\]"""
    r"""|process\.env(?:\.(?P<attr>[A-Za-z_][A-Za-z0-9_]{0,63})|\[["'](?P<key>[A-Za-z_][A-Za-z0-9_]{0,63})["']\])"""
    r""")(?:\.strip\(\))?[\s\\]{0,32}(?:or(?![A-Za-z0-9_])|\|\||\?\?)[\s\\(]{0,32}"""
)
_STR_PREFIX_RE: Final[re.Pattern[str]] = re.compile(r"(?i)(?:rb|br|rf|fr|[rbuft])(?=['\"])")
_GAP_RE: Final[re.Pattern[str]] = re.compile(r"[\s\\]{0,32}")
# What may sit between an empty literal and more text joined onto it (whitespace, line
# continuations, comments and column-0 diff prefixes).
_FILLER_RE: Final[re.Pattern[str]] = re.compile(r"(?m)(?:[\s\\]|^[+-]|#[^\n]*+|//[^\n]*+)*+")
_STRING_JOIN_RE: Final[re.Pattern[str]] = re.compile(r"""[rRbBuUfFtT]{0,2}["']|[+.]""")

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
    r"""|(?:os\.environ\.get|os\.getenv)\([ \t]*(?:["'][A-Za-z_][A-Za-z0-9_]{0,63}["']|[a-z_][a-z0-9_]{0,31})(?:[ \t]*,[ \t]*(?:None|""|''))?[ \t]*\)(?:\.strip\(\))?"""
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


def _is_safe_assignment(
    view: str, match: re.Match[str], key_class: KeyClass, line_end: int
) -> bool:
    """Return True only if a credential-named assignment provably holds no secret."""
    key, quote, op = match.groups()
    start = match.end()
    if start >= len(view):
        return True

    # Newline immediately after ':' or '=' (YAML block / wrapped JSON).
    if view[start] in "\r\n":
        return not view[start:].strip()

    probe_end = min(line_end, start + 160)
    key_start = match.start(1)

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
        return True

    # Exact safe scalar constant on ambiguous keys inside structured JSON/code
    # regardless of total line length (e.g. `{"secret":true,"x":1}` or
    # `[{"secret":true},{"a":1}]` on a >256-char line; still rejects `secret: true,CANARY`).
    if (
        key_class == "ambiguous"
        and op == ":"
        and _SAFE_CONST_STRUCT_NEXT_RE.match(view, start, probe_end) is not None
    ):
        return True

    # Short full-line exemptions (strictly O(1) bounded to <= _MAX_EXEMPT_REST_LEN).
    if line_end - start > _MAX_EXEMPT_REST_LEN:
        return False
    rest_clean = view[start:line_end].rstrip("\r")

    # Read-only environment lookup without a literal secret default
    # (e.g. `api_key = os.environ["OPENAI_API_KEY"]`).
    if op in ("=", ":=", ":") and _SAFE_ENV_LOOKUP_RE.fullmatch(rest_clean) is not None:
        return True

    # FlashProve clipped tensor metadata (`"s":[1,2],"secret":f\n`).
    if (
        key == "secret"
        and quote == '"'
        and op == ":"
        and rest_clean == "f"
        and line_end < len(view)
        and _FLASHPROVE_TENSOR_PREFIX_RE.search(view[max(0, key_start - 64) : key_start])
    ):
        return True

    # FlashProve Rust `secret: input.or("secret", ident)` (no string literal fallback).
    if (
        key == "secret"
        and not quote
        and op == ":"
        and _FLASHPROVE_INPUT_OR_RE.fullmatch(rest_clean)
    ):
        return True

    # Exact safe constant on ambiguous keys (e.g., `let token = 5;`, `"secret":true`).
    if key_class == "ambiguous" and _SAFE_CONST_EOL_RE.fullmatch(rest_clean):
        return True

    # Strict full-line type annotation (`secret: [u8; 32],`, `def tokenize(token: str): return token.strip()`).
    if not quote and op == ":" and _is_safe_type_annotation(rest_clean):
        return True

    # Strict full-line code expression on bare ambiguous keys.
    return key_class == "ambiguous" and _is_safe_ambiguous_code_expr(
        view, match, key, quote, op, rest_clean
    )


def _has_url_credential(text: str) -> bool:
    """Linear-time URL userinfo check, including URLs an older scrubber or a cut damaged."""
    if next(iter_url_credentials(text, _URL_MARK_RE), None) is not None:
        return True
    if "\\" in text and _BACKSLASH_LOGIN_RE.search(text) is not None:
        return True
    if "truncated" not in text.lower():
        return False
    cuts = [match.span() for match in _TRUNCATION_RE.finditer(text)]
    prev_end = 0
    for idx, (start, end) in enumerate(cuts):
        next_start = cuts[idx + 1][0] if idx + 1 < len(cuts) else len(text)
        if _CUT_URL_TAIL_RE.match(text, end, next_start) is not None:
            return True
        words = text[prev_end:start].rsplit(None, 1)
        prev_end = end
        if not words or text[start - 1].isspace() or "://" not in words[-1]:
            continue
        # The cut may have removed the `@`, so treat it as one.
        if url_credential_start(words[-1], _URL_MARK_RE, len(words[-1])) >= 0:
            return True
        # Or it fell inside the userinfo, leaving the `@` at the start of the rest.
        if _URL_AUTHORITY_CUT_RE.search(words[-1]) is not None and (
            _CUT_USERINFO_TAIL_RE.match(text, end, next_start) is not None
        ):
            return True
    return False


def _extract_cli_value_span(
    text: str, val_start: int, line_end: int
) -> tuple[Literal["empty", "word", "complex"], int, int]:
    """Consume a full shell word immediately following a CLI credential flag."""
    if val_start >= line_end:
        return "empty", val_start, val_start
    clean_end = line_end - 1 if line_end > val_start and text[line_end - 1] == "\r" else line_end
    if val_start >= clean_end:
        return "empty", val_start, val_start

    first_ch = text[val_start]
    if first_ch in "\\`":
        return "complex", val_start, clean_end
    if first_ch in " \t;|&)":
        return "empty", val_start, val_start

    limit = min(clean_end, val_start + _MAX_INLINE_QUOTED_LEN)
    pos = val_start
    while pos < limit:
        ch = text[pos]
        if ch in ("'", '"'):
            closing = text.find(ch, pos + 1, limit)
            if closing < 0:
                return "complex", val_start, clean_end
            inner = text[pos + 1 : closing]
            if "\\" in inner or (ch == '"' and ("$(" in inner or "`" in inner)):
                return "complex", val_start, clean_end
            pos = closing + 1
            continue
        if ch in " \t;|&)":
            break
        if ch in "\\`" or text.startswith("$(", pos) or text.startswith("<<", pos):
            return "complex", val_start, clean_end
        pos += 1
    else:
        if pos < clean_end and text[pos] not in " \t;|&)":
            return "complex", val_start, clean_end
    return ("empty" if pos == val_start else "word"), val_start, pos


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


def _has_cli_credential(text: str) -> bool:
    """Detect CLI credential flag values in strictly linear O(N) time."""
    if "-" not in text:
        return False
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
                return True
        kind, s, e = _extract_cli_value_span(text, val_start, cur_line_end)
        if kind == "empty":
            continue
        # Allow safe scalar constants on ambiguous bare flags (`--token 0`, `--secret false`).
        if key_class == "ambiguous" and _SAFE_CONST_EOL_RE.fullmatch(text[s:e]):
            continue
        return True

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
                    if _extract_cli_value_span(text, val_start, seg_line_end)[0] != "empty":
                        return True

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
                    if kind == "complex" or (kind == "word" and ":" in text[s:e]):
                        return True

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
                        if _extract_cli_value_span(text, val_start, seg_line_end)[0] != "empty":
                            return True
                    if len(seen_kinds) == 3:
                        break
    return False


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


def _literal_value_end(text: str, start: int) -> int | None:
    """Return the end of a non-empty string literal at ``start``, or ``None`` if there is none.

    An empty literal counts as non-empty when more text is joined onto it. A literal
    with no closing quote in reach ends at ``len(text)``.
    """
    prefix = _STR_PREFIX_RE.match(text, start)
    q_pos = start if prefix is None else prefix.end()
    quote = text[q_pos : q_pos + 1]
    if quote not in ("'", '"'):
        return None
    if text.startswith(quote, q_pos + 1) and not text.startswith(quote, q_pos + 2):
        after = q_pos + 2
        filler = _FILLER_RE.match(text, after, after + _MAX_FILLER_LEN)
        end = after if filler is None else filler.end()
        joined = end - after >= _MAX_FILLER_LEN or _STRING_JOIN_RE.match(text, end)
        return len(text) if joined else None
    closing = text.find(quote, q_pos + 1, q_pos + _MAX_INLINE_QUOTED_LEN)
    return len(text) if closing < 0 else closing + 1


def _gap_end(text: str, pos: int) -> int:
    gap = _GAP_RE.match(text, pos)
    return pos if gap is None else gap.end()


def _has_call_or_tuple_secret(text: str) -> bool:
    """Detect literal secrets in env/dict calls and 2-element tuples/lists in O(N) time.

    Catches ``os.getenv("API_KEY", "<val>")``, ``os.environ.setdefault("API_KEY", "<val>")``,
    ``dict.get("api_key", "<val>")``, ``("api_key", "<val>")``, ``["api_key", "<val>"]``,
    and env lookups with a fallback operator (``os.getenv("API_KEY") or "<val>"``).
    """
    if "'" not in text and '"' not in text:
        return False

    # 1. Env / dict lookup calls with literal fallback or set value.
    for m in _CALL_CRED_ARG_RE.finditer(text):
        if (
            classify_credential_key(m.group(2)) != "none"
            and _literal_value_end(text, m.end()) is not None
        ):
            return True

    # 2. Credential tuple/list pairs: `("api_key", "<val>")`, `["api_key", "<val>"]`.
    for m in _TUPLE_CRED_PAIR_RE.finditer(text):
        if classify_credential_key(m.group(3)) == "none":
            continue
        end = _literal_value_end(text, m.end())
        if end is None:
            continue
        # Spare only lists where a comma leads to a further element, such as the field
        # names `("api_key", "base_url", "model")`.
        probe = _gap_end(text, end)
        if not text.startswith(",", probe):
            return True
        if text.startswith(")" if m.group(1) == "(" else "]", _gap_end(text, probe + 1)):
            return True

    # 3. Env lookup with a literal fallback: `os.getenv("API_KEY") or "<val>"`.
    for m in _ENV_FALLBACK_RE.finditer(text):
        name = m.group("call") or m.group("item") or m.group("attr") or m.group("key")
        if (
            classify_credential_key(name) != "none"
            and _literal_value_end(text, m.end()) is not None
        ):
            return True
    return False


def _has_netrc_secret(text: str) -> bool:
    """Detect single-line and multiline ``.netrc`` password entries in linear O(N) time."""
    lower = text.lower()
    if "password" not in lower or not (
        "machine" in lower or "login" in lower or "default" in lower
    ):
        return False
    n = len(text)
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
                if _extract_cli_value_span(text, pm.end(), line_end)[0] != "empty":
                    return True
        pos = line_end + 1
    return False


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


def _has_shell_export_secret(text: str) -> bool:
    """Detect fish ``set -x VAR VAL`` and csh ``setenv VAR VAL`` secrets in O(N) time."""
    if "set" not in text:
        return False
    n = len(text)
    for pattern in (_FISH_SET_RE, _SETENV_RE):
        cur_line_end = -1
        for m in pattern.finditer(text):
            if pattern is _FISH_SET_RE and not _fish_set_has_assign_flags(m.group(1)):
                continue
            key_class = classify_credential_key(m.group(m.lastindex or 1))
            if key_class == "none":
                continue
            val_start = m.end()
            if val_start > cur_line_end:
                nl = text.find("\n", val_start)
                cur_line_end = n if nl < 0 else nl
            kind, s, e = _extract_cli_value_span(text, val_start, cur_line_end)
            if kind == "empty":
                continue
            if key_class == "ambiguous" and _SAFE_CONST_EOL_RE.fullmatch(text[s:e]):
                continue
            return True
    return False


def _has_xml_secret(text: str) -> bool:
    """Detect secrets inside matching XML credential elements in strictly O(N) time.

    Requires a matching closing tag ``</tag>`` so Rust/C++/TS generics like
    ``Option<Token>`` or ``Arc<Secret>`` are never false-matched.
    """
    if "</" not in text:
        return False
    closes_by_tag: dict[str, list[int]] = {}
    for cm in _XML_CLOSE_TAG_RE.finditer(text):
        full_tag = cm.group(1)
        local_name = full_tag.rsplit(":", 1)[-1]
        if classify_credential_key(local_name) == "none":
            continue
        closes_by_tag.setdefault(full_tag.lower(), []).append(cm.start())
    if not closes_by_tag:
        return False

    cursors: dict[str, int] = {k: 0 for k in closes_by_tag}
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
            return True
        inner_stripped = text[val_start:close_start].strip()
        if not inner_stripped:
            continue
        local_name = om.group(1).rsplit(":", 1)[-1]
        if classify_credential_key(local_name) == "ambiguous" and _SAFE_CONST_EOL_RE.fullmatch(
            inner_stripped
        ):
            continue
        return True
    return False


def _clean_extras(extra_secrets: Sequence[str]) -> tuple[str, ...]:
    return tuple(sorted({s for s in extra_secrets if s and s.strip()}, key=len, reverse=True))


def _matches_extra(text: str, extras: tuple[str, ...]) -> bool:
    if not extras:
        return False
    stripped = _REDACTED_TAG_RE.sub("", text)
    return any(secret in stripped for secret in extras)


def detect_credential(
    text: str, extra_secrets: Sequence[str] = (), *, tokens_only: bool = False
) -> str | None:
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

    # An earlier scrubber found a credential here, and may have left the rest of it.
    if _CREDENTIAL_TAG_RE.search(view):
        return "credential_tag"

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
    if "authorization" in lower_view and _AUTH_HEADER_RE.search(view):
        return "auth_header"

    # URL embedded credentials (user:pass@ or userinfo-only TOKEN@). Decoding can turn a
    # backslash in a password into a line break, so check the original text as well.
    if _has_url_credential(view) or (view != text and _has_url_credential(text)):
        return "url_userinfo"

    if tokens_only:
        # Reassembled fragments have no reliable assignment or command syntax.
        return None

    # CLI credential flags, fish `set -x` and csh `setenv` exports.
    if _has_cli_credential(view) or _has_shell_export_secret(view):
        return "cli_flag"

    # Env/dict lookup defaults, credential pairs, .netrc entries, and XML elements.
    if _has_call_or_tuple_secret(view) or _has_netrc_secret(view) or _has_xml_secret(view):
        return "key_value_leak"

    # Key=value / key:value / subscript credential assignments and multi-word prose
    # pairs like `API key: <value>` (cached line bounds -> O(N)).
    if ":" in view or "=" in view:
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
            if key_class != "none" and not _is_safe_assignment(
                view, match, key_class, cur_line_end
            ):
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
    extras = _clean_extras(extra_secrets)
    current = text
    if extras:
        # Existing tags match first so an extra such as "RED" cannot corrupt them.
        alternatives = "|".join(re.escape(s) for s in extras)
        current = re.sub(_REDACTED_TAG_RE.pattern + "|" + alternatives, REDACTED, current)
    current, _ = scrub_pii(current)
    current = _REDACTED_TAG_RE.sub(REDACTED, current)
    # Masking can expose a new match, and escaped extras are only visible to the detector.
    if (extras or current != text) and detect_credential(current, extras) is not None:
        return REDACTED
    return current


def redact_context_field(text: str, extra_secrets: Sequence[str] = ()) -> str:
    """Redact a training context field (system, user, tool observation).

    Like ``redact_secrets``, except that a literal extra secret also blanks the field.
    """
    if _matches_extra(text, _clean_extras(extra_secrets)):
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
