"""Pure Layer-0 deterministic MAP-Elites / branched niche frontier archive.

Maintains a verified, immutable frontier of elite solutions partitioned across
structural diff niches so multi-agent search explores distinct code regions
instead of collapsing onto a single local basin. Pure stdlib, no I/O, clocks,
or PRNGs.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field, replace
from math import isfinite, log, sqrt
from typing import Literal, cast

SizeBucket = Literal["tiny", "small", "medium", "large"]
ScopeBucket = Literal["single_file", "focused_multi", "broad"]
NicheAxis = Literal["path", "path_size", "path_scope", "dir_scope"]
Direction = Literal["minimize", "maximize"]

ARCHIVE_SCHEMA_VERSION = 1

_VALID_SIZE_BUCKETS: frozenset[str] = frozenset({"tiny", "small", "medium", "large"})
_VALID_SCOPE_BUCKETS: frozenset[str] = frozenset({"single_file", "focused_multi", "broad"})
_VALID_NICHE_AXES: frozenset[str] = frozenset({"path", "path_size", "path_scope", "dir_scope"})
_VALID_DIRECTIONS: frozenset[str] = frozenset({"minimize", "maximize"})

_EMPTY_PATH = "<empty>"
_MAX_SAFE_INT = (1 << 63) - 1

_HUNK_HEADER_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
_BINARY_FILES_PREFIX = "Binary files "
_BINARY_FILES_SUFFIX = " differ"

_TOP_LEVEL_KEYS: frozenset[str] = frozenset(
    {"version", "direction", "baseline_metric", "config", "entries", "seen_attempt_ids"}
)
_CONFIG_KEYS: frozenset[str] = frozenset(
    {"axis", "max_niches", "noise_floor_ratio", "min_delta", "exploration_c"}
)
_ENTRY_KEYS: frozenset[str] = frozenset(
    {
        "attempt_id",
        "niche_key",
        "metric",
        "parent_attempt_id",
        "selections",
        "offspring_improvements",
        "step_added",
        "descriptor",
    }
)
_DESCRIPTOR_KEYS: frozenset[str] = frozenset(
    {
        "touched_paths",
        "primary_path",
        "primary_paths",
        "churn_lines",
        "size_bucket",
        "scope_bucket",
        "niche_key",
    }
)

# FIPS 180-4 SHA-256 constants (pure Python so Layer-0 core needs no hashlib import).
_SHA256_H0: tuple[int, ...] = (
    0x6A09E667,
    0xBB67AE85,
    0x3C6EF372,
    0xA54FF53A,
    0x510E527F,
    0x9B05688C,
    0x1F83D9AB,
    0x5BE0CD19,
)
_SHA256_K: tuple[int, ...] = (
    0x428A2F98,
    0x71374491,
    0xB5C0FBCF,
    0xE9B5DBA5,
    0x3956C25B,
    0x59F111F1,
    0x923F82A4,
    0xAB1C5ED5,
    0xD807AA98,
    0x12835B01,
    0x243185BE,
    0x550C7DC3,
    0x72BE5D74,
    0x80DEB1FE,
    0x9BDC06A7,
    0xC19BF174,
    0xE49B69C1,
    0xEFBE4786,
    0x0FC19DC6,
    0x240CA1CC,
    0x2DE92C6F,
    0x4A7484AA,
    0x5CB0A9DC,
    0x76F988DA,
    0x983E5152,
    0xA831C66D,
    0xB00327C8,
    0xBF597FC7,
    0xC6E00BF3,
    0xD5A79147,
    0x06CA6351,
    0x14292967,
    0x27B70A85,
    0x2E1B2138,
    0x4D2C6DFC,
    0x53380D13,
    0x650A7354,
    0x766A0ABB,
    0x81C2C92E,
    0x92722C85,
    0xA2BFE8A1,
    0xA81A664B,
    0xC24B8B70,
    0xC76C51A3,
    0xD192E819,
    0xD6990624,
    0xF40E3585,
    0x106AA070,
    0x19A4C116,
    0x1E376C08,
    0x2748774C,
    0x34B0BCB5,
    0x391C0CB3,
    0x4ED8AA4A,
    0x5B9CCA4F,
    0x682E6FF3,
    0x748F82EE,
    0x78A5636F,
    0x84C87814,
    0x8CC70208,
    0x90BEFFFA,
    0xA4506CEB,
    0xBEF9A3F7,
    0xC67178F2,
)
_MASK32 = 0xFFFFFFFF


def _rotr32(value: int, shift: int) -> int:
    return ((value >> shift) | ((value << (32 - shift)) & _MASK32)) & _MASK32


def _sha256_hex(text: str) -> str:
    """Compute exact FIPS 180-4 SHA-256 hex digest over UTF-8 text."""
    data = bytearray(text.encode("utf-8"))
    bit_len = len(data) * 8
    data.append(0x80)
    while (len(data) % 64) != 56:
        data.append(0x00)
    data.extend(bit_len.to_bytes(8, "big"))

    h0, h1, h2, h3, h4, h5, h6, h7 = _SHA256_H0
    for offset in range(0, len(data), 64):
        w = [int.from_bytes(data[offset + i : offset + i + 4], "big") for i in range(0, 64, 4)]
        for i in range(16, 64):
            s0 = _rotr32(w[i - 15], 7) ^ _rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3)
            s1 = _rotr32(w[i - 2], 17) ^ _rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10)
            w.append((w[i - 16] + s0 + w[i - 7] + s1) & _MASK32)

        a, b, c, d, e, f, g, h = h0, h1, h2, h3, h4, h5, h6, h7
        for i in range(64):
            s1 = _rotr32(e, 6) ^ _rotr32(e, 11) ^ _rotr32(e, 25)
            ch = (e & f) ^ ((~e & _MASK32) & g)
            temp1 = (h + s1 + ch + _SHA256_K[i] + w[i]) & _MASK32
            s0 = _rotr32(a, 2) ^ _rotr32(a, 13) ^ _rotr32(a, 22)
            maj = (a & b) ^ (a & c) ^ (b & c)
            temp2 = (s0 + maj) & _MASK32

            h = g
            g = f
            f = e
            e = (d + temp1) & _MASK32
            d = c
            c = b
            b = a
            a = (temp1 + temp2) & _MASK32

        h0 = (h0 + a) & _MASK32
        h1 = (h1 + b) & _MASK32
        h2 = (h2 + c) & _MASK32
        h3 = (h3 + d) & _MASK32
        h4 = (h4 + e) & _MASK32
        h5 = (h5 + f) & _MASK32
        h6 = (h6 + g) & _MASK32
        h7 = (h7 + h) & _MASK32

    return f"{h0:08x}{h1:08x}{h2:08x}{h3:08x}{h4:08x}{h5:08x}{h6:08x}{h7:08x}"


class _FrozenMapping[V](Mapping[str, V]):
    """Deeply immutable, hashable, tuple-backed Mapping (Layer-0 pure stdlib)."""

    __slots__ = ("_hash", "_items", "_keys")

    _keys: tuple[str, ...]
    _items: tuple[tuple[str, V], ...]
    _hash: int

    def __init__(self, data: Mapping[str, V]) -> None:
        try:
            object.__getattribute__(self, "_items")
        except AttributeError:
            pass
        else:
            raise TypeError("_FrozenMapping is immutable and cannot be reinitialized")
        items = tuple(sorted(data.items(), key=lambda kv: kv[0]))
        keys = tuple(k for k, _ in items)
        object.__setattr__(self, "_items", items)
        object.__setattr__(self, "_keys", keys)
        object.__setattr__(self, "_hash", hash(items))

    def __setattr__(self, name: str, value: object) -> None:
        raise TypeError("_FrozenMapping is immutable and does not support attribute assignment")

    def __delattr__(self, name: str) -> None:
        raise TypeError("_FrozenMapping is immutable and does not support attribute deletion")

    def _find_index(self, key: object) -> int:
        if type(key) is not str:
            return -1
        keys = self._keys
        lo = 0
        hi = len(keys)
        while lo < hi:
            mid = (lo + hi) // 2
            mid_key = keys[mid]
            if mid_key == key:
                return mid
            if mid_key < key:
                lo = mid + 1
            else:
                hi = mid
        return -1

    def __getitem__(self, key: str) -> V:
        idx = self._find_index(key)
        if idx < 0:
            raise KeyError(key)
        return self._items[idx][1]

    def __contains__(self, key: object) -> bool:
        return self._find_index(key) >= 0

    def __iter__(self) -> Iterator[str]:
        return iter(self._keys)

    def __len__(self) -> int:
        return len(self._items)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, _FrozenMapping):
            typed_frozen = cast(_FrozenMapping[object], other)
            return self._items == typed_frozen._items
        if isinstance(other, Mapping):
            typed_other = cast(Mapping[object, object], other)
            if len(self._items) != len(typed_other):
                return False
            return all(k in typed_other and typed_other[k] == v for k, v in self._items)
        return NotImplemented

    def __hash__(self) -> int:
        return self._hash

    def __repr__(self) -> str:
        inner = ", ".join(f"{k!r}: {v!r}" for k, v in self._items)
        return f"FrozenMapping({{{inner}}})"


def _require_valid_utf8_str(value: str, name: str) -> str:
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError(f"{name} must be valid UTF-8 (no lone surrogates)") from exc
    return value


def _require_nonempty_str(value: object, name: str) -> str:
    if type(value) is not str or not value or value != value.strip():
        raise ValueError(f"{name} must be a non-empty string without surrounding whitespace")
    return _require_valid_utf8_str(value, name)


def _require_int(
    value: object,
    name: str,
    *,
    minimum: int = 0,
    maximum: int | None = _MAX_SAFE_INT,
) -> int:
    if type(value) is not int:
        raise ValueError(f"{name} must be an int (not bool)")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name} must be <= {maximum}, got {value}")
    return value


def _require_finite_float(
    value: object,
    name: str,
    *,
    minimum: float | None = None,
) -> float:
    if type(value) not in (int, float):
        raise ValueError(f"{name} must be a finite float (not bool)")
    try:
        numeric = float(cast(int | float, value))
    except OverflowError as exc:
        raise ValueError(f"{name} out of finite float range") from exc
    if not isfinite(numeric):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if minimum is not None and numeric < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {numeric}")
    return 0.0 if numeric == 0.0 else numeric


def _require_bool(value: object, name: str) -> bool:
    if type(value) is not bool:
        raise ValueError(f"{name} must be a bool")
    return value


def _require_axis(value: object, name: str) -> NicheAxis:
    if type(value) is not str or value not in _VALID_NICHE_AXES:
        raise ValueError(f"{name} must be one of {sorted(_VALID_NICHE_AXES)}, got {value!r}")
    return cast(NicheAxis, value)


def _require_direction(value: object, name: str) -> Direction:
    if type(value) is not str or value not in _VALID_DIRECTIONS:
        raise ValueError(f"{name} must be one of {sorted(_VALID_DIRECTIONS)}, got {value!r}")
    return cast(Direction, value)


def _require_size_bucket(value: object, name: str) -> SizeBucket:
    if type(value) is not str or value not in _VALID_SIZE_BUCKETS:
        raise ValueError(f"{name} must be one of {sorted(_VALID_SIZE_BUCKETS)}, got {value!r}")
    return cast(SizeBucket, value)


def _require_scope_bucket(value: object, name: str) -> ScopeBucket:
    if type(value) is not str or value not in _VALID_SCOPE_BUCKETS:
        raise ValueError(f"{name} must be one of {sorted(_VALID_SCOPE_BUCKETS)}, got {value!r}")
    return cast(ScopeBucket, value)


def _size_bucket_for_churn(churn_lines: int) -> SizeBucket:
    if churn_lines <= 15:
        return "tiny"
    if churn_lines <= 60:
        return "small"
    if churn_lines <= 200:
        return "medium"
    return "large"


def _scope_bucket_for_file_count(file_count: int) -> ScopeBucket:
    if file_count <= 1:
        return "single_file"
    if file_count <= 3:
        return "focused_multi"
    return "broad"


def _primary_dir(primary_path: str) -> str:
    if primary_path == _EMPTY_PATH:
        return _EMPTY_PATH
    if "/" not in primary_path:
        return "."
    return primary_path.rsplit("/", 1)[0]


def _split_diff_lines(text: str) -> list[str]:
    """Split diff text strictly on LF/CRLF without splitting on Unicode line separators."""
    if not text:
        return []
    raw_lines = text.split("\n")
    if raw_lines and raw_lines[-1] == "":
        raw_lines.pop()
    return [line[:-1] if line.endswith("\r") else line for line in raw_lines]


def _unescape_git_path(quoted: str) -> str:
    """Decode a git C-quoted path token (strips surrounding double quotes)."""
    body = quoted[1:-1]
    _require_valid_utf8_str(body, "quoted diff path")
    out = bytearray()
    i = 0
    length = len(body)
    single_escapes: dict[str, int] = {
        "a": 0x07,
        "b": 0x08,
        "t": 0x09,
        "n": 0x0A,
        "v": 0x0B,
        "f": 0x0C,
        "r": 0x0D,
        '"': 0x22,
        "\\": 0x5C,
    }
    while i < length:
        ch = body[i]
        if ch != "\\":
            out.extend(ch.encode("utf-8"))
            i += 1
            continue
        i += 1
        if i >= length:
            out.append(0x5C)
            break
        esc = body[i]
        if esc in single_escapes:
            out.append(single_escapes[esc])
            i += 1
        elif "0" <= esc <= "7":
            end = i + 1
            while end < length and end < i + 3 and "0" <= body[end] <= "7":
                end += 1
            out.append(int(body[i:end], 8) & 0xFF)
            i = end
        else:
            out.extend(esc.encode("utf-8"))
            i += 1
    return out.decode("utf-8", errors="replace")


def _extract_quoted_token(raw: str) -> str:
    """Extract a leading C-quoted token, ignoring any trailing tab timestamp."""
    i = 1
    while i < len(raw):
        if raw[i] == "\\":
            i += 2
            continue
        if raw[i] == '"':
            return raw[: i + 1]
        i += 1
    return raw


def _normalize_diff_path(raw: str, *, expected_prefix: str | None = None) -> str | None:
    """Normalize a unified diff path token; return None for /dev/null, empty, or escaping `..`.

    Assumes standard git diff default `a/` and `b/` prefixes (as produced by
    `git diff` without `--no-prefix` or custom `--src-prefix`/`--dst-prefix`).
    Normalizes backslashes to forward slashes, collapses redundant `.` and empty
    segments, resolves in-tree `..` segments, and rejects paths that traverse
    above the repository root.
    """
    token = raw[:-1] if raw.endswith("\r") else raw
    if not token:
        return None
    if token.startswith('"'):
        quoted = _extract_quoted_token(token)
        if quoted.endswith('"') and len(quoted) >= 2:
            token = _unescape_git_path(quoted)
        else:
            token = token.split("\t", 1)[0]
    else:
        token = token.split("\t", 1)[0]
    if not token or token == "/dev/null":
        return None
    token = token.replace("\\", "/")
    if token == "/dev/null":
        return None
    if expected_prefix is not None:
        if expected_prefix and token.startswith(expected_prefix):
            token = token[len(expected_prefix) :]
    elif token.startswith(("a/", "b/")):
        token = token[2:]
    while True:
        token = token.strip()
        if not token:
            return None
        parts: list[str] = []
        for segment in token.split("/"):
            if not segment or segment == ".":
                continue
            if segment == "..":
                if not parts:
                    return None
                parts.pop()
                continue
            parts.append(segment)
        if not parts:
            return None
        normalized = "/".join(parts).strip()
        if not normalized or normalized == ".":
            return None
        if normalized == token:
            return normalized
        token = normalized


def _parse_binary_files_line(body: str) -> str | None:
    """Extract the target path from the body of a standalone `Binary files <body> differ` line."""
    if not body:
        return None
    if body.startswith("/dev/null and "):
        return _normalize_diff_path(body[len("/dev/null and ") :], expected_prefix="b/")
    if body.endswith(" and /dev/null"):
        return _normalize_diff_path(body[: -len(" and /dev/null")], expected_prefix="a/")

    sep = " and "
    sep_len = len(sep)
    if len(body) > sep_len and (len(body) - sep_len) % 2 == 0:
        side_len = (len(body) - sep_len) // 2
        if body[side_len : side_len + sep_len] == sep:
            left_raw = body[:side_len]
            right_raw = body[side_len + sep_len :]
            if (
                left_raw[:2] in ("a/", "a\\")
                and right_raw[:2] in ("b/", "b\\")
                and left_raw[2:] == right_raw[2:]
            ):
                return _normalize_diff_path(right_raw, expected_prefix="b/")
            if (
                left_raw.startswith('"a/')
                and left_raw.endswith('"')
                and right_raw.startswith('"b/')
                and right_raw.endswith('"')
                and left_raw[3:] == right_raw[3:]
            ):
                return _normalize_diff_path(right_raw, expected_prefix="b/")

    if body.startswith('"'):
        quoted_left = _extract_quoted_token(body)
        if quoted_left.endswith('"') and len(quoted_left) >= 2:
            after = body[len(quoted_left) :]
            if after.startswith(sep):
                left = _normalize_diff_path(quoted_left, expected_prefix="a/")
                right = _normalize_diff_path(after[sep_len:], expected_prefix="b/")
                return right if right is not None else left

    quoted_b = body.find(' and "b/')
    if quoted_b != -1:
        left = _normalize_diff_path(body[:quoted_b], expected_prefix="a/")
        right = _normalize_diff_path(body[quoted_b + sep_len :], expected_prefix="b/")
        return right if right is not None else left

    plain_b = body.rfind(" and b/")
    if plain_b != -1:
        left = _normalize_diff_path(body[:plain_b], expected_prefix="a/")
        right = _normalize_diff_path(body[plain_b + sep_len :], expected_prefix="b/")
        return right if right is not None else left

    if sep in body:
        left_raw, right_raw = body.split(sep, 1)
        left = _normalize_diff_path(left_raw, expected_prefix="a/")
        right = _normalize_diff_path(right_raw, expected_prefix="b/")
        return right if right is not None else left
    return None


def _split_git_diff_header(rest: str) -> tuple[str | None, str | None]:
    """Parse `<old> <new>` from a `diff --git <old> <new>` line, including spaces."""
    rest = rest[:-1] if rest.endswith("\r") else rest
    if not rest:
        return (None, None)

    # Parse quoted tokens if the header starts with a C-quoted path.
    if rest.startswith('"'):
        i = 1
        while i < len(rest):
            if rest[i] == "\\":
                i += 2
                continue
            if rest[i] == '"':
                break
            i += 1
        if i < len(rest):
            left_raw = rest[: i + 1]
            right_raw = rest[i + 1 :].lstrip(" ")
            return (
                _normalize_diff_path(left_raw, expected_prefix="a/"),
                _normalize_diff_path(right_raw, expected_prefix="b/"),
            )

    # Fast exact match for identical unquoted a/<path> b/<path> (handles arbitrary spaces).
    if len(rest) % 2 == 1:
        mid = len(rest) // 2
        if rest[mid] == " ":
            left_raw = rest[:mid]
            right_raw = rest[mid + 1 :]
            if (
                left_raw.startswith("a/")
                and right_raw.startswith("b/")
                and left_raw[2:] == right_raw[2:]
            ):
                normalized = _normalize_diff_path(right_raw, expected_prefix="b/")
                return (normalized, normalized)

    # Handle unquoted rename with spaces: split on ` b/` or ` "b/`.
    quoted_sep = rest.find(' "b/')
    if quoted_sep != -1:
        left_raw = rest[:quoted_sep]
        right_raw = rest[quoted_sep + 1 :]
        return (
            _normalize_diff_path(left_raw, expected_prefix="a/"),
            _normalize_diff_path(right_raw, expected_prefix="b/"),
        )

    sep = rest.rfind(" b/")
    if sep != -1:
        left_raw = rest[:sep]
        right_raw = rest[sep + 1 :]
        return (
            _normalize_diff_path(left_raw, expected_prefix="a/"),
            _normalize_diff_path(right_raw, expected_prefix="b/"),
        )

    parts = rest.split(" ", 1)
    if len(parts) == 2:
        return (
            _normalize_diff_path(parts[0], expected_prefix="a/"),
            _normalize_diff_path(parts[1], expected_prefix="b/"),
        )
    return (_normalize_diff_path(rest, expected_prefix="a/"), None)


@dataclass(frozen=True)
class NicheConfig:
    """Configuration for MAP-Elites niche binning, promotion thresholds, and UCB."""

    axis: NicheAxis = "path_scope"
    max_niches: int = 64
    noise_floor_ratio: float = 0.01
    min_delta: float = 0.0
    exploration_c: float = 1.0

    def __post_init__(self) -> None:
        _require_axis(self.axis, "axis")
        _require_int(self.max_niches, "max_niches", minimum=1)
        ratio = _require_finite_float(self.noise_floor_ratio, "noise_floor_ratio", minimum=0.0)
        delta = _require_finite_float(self.min_delta, "min_delta", minimum=0.0)
        exp_c = _require_finite_float(self.exploration_c, "exploration_c", minimum=0.0)
        object.__setattr__(self, "noise_floor_ratio", ratio)
        object.__setattr__(self, "min_delta", delta)
        object.__setattr__(self, "exploration_c", exp_c)


@dataclass(frozen=True)
class DiffDescriptor:
    """Deterministic structural descriptor extracted from a unified diff."""

    touched_paths: tuple[str, ...]
    primary_path: str
    churn_lines: int
    size_bucket: SizeBucket
    scope_bucket: ScopeBucket
    niche_key: str
    primary_paths: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if type(self.touched_paths) is not tuple:
            raise ValueError("touched_paths must be a tuple[str, ...]")
        seen_touched: set[str] = set()
        for path in cast(tuple[object, ...], self.touched_paths):
            cleaned = _require_nonempty_str(path, "touched_paths entry")
            if cleaned in seen_touched:
                raise ValueError(f"duplicate path in touched_paths: {cleaned!r}")
            seen_touched.add(cleaned)
        if list(self.touched_paths) != sorted(self.touched_paths):
            raise ValueError("touched_paths must be sorted in ascending lexicographical order")

        _require_nonempty_str(self.primary_path, "primary_path")
        if self.touched_paths:
            if self.primary_path not in seen_touched:
                raise ValueError("primary_path must belong to touched_paths when non-empty")
        elif self.primary_path != _EMPTY_PATH:
            raise ValueError(f"primary_path must be {_EMPTY_PATH!r} when touched_paths is empty")

        churn = _require_int(self.churn_lines, "churn_lines", minimum=0)
        size_b = _require_size_bucket(self.size_bucket, "size_bucket")
        expected_size = _size_bucket_for_churn(churn)
        if size_b != expected_size:
            raise ValueError(
                f"size_bucket {size_b!r} does not match churn_lines={churn} "
                f"(expected {expected_size!r})"
            )

        scope_b = _require_scope_bucket(self.scope_bucket, "scope_bucket")
        expected_scope = _scope_bucket_for_file_count(len(self.touched_paths))
        if scope_b != expected_scope:
            raise ValueError(
                f"scope_bucket {scope_b!r} does not match file count {len(self.touched_paths)} "
                f"(expected {expected_scope!r})"
            )

        _require_nonempty_str(self.niche_key, "niche_key")

        if type(self.primary_paths) is not tuple:
            raise ValueError("primary_paths must be a tuple[str, ...]")
        seen_primary: set[str] = set()
        for path in cast(tuple[object, ...], self.primary_paths):
            cleaned = _require_nonempty_str(path, "primary_paths entry")
            if cleaned in seen_primary:
                raise ValueError(f"duplicate path in primary_paths: {cleaned!r}")
            if cleaned not in seen_touched:
                raise ValueError(f"primary_paths entry {cleaned!r} must be in touched_paths")
            seen_primary.add(cleaned)
        if self.primary_paths and self.primary_paths[0] != self.primary_path:
            raise ValueError("primary_paths[0] must equal primary_path when provided")


def compute_niche_key(descriptor: DiffDescriptor, axis: NicheAxis = "path_scope") -> str:
    """Project a DiffDescriptor onto a canonical niche key for the given axis."""
    if not isinstance(descriptor, DiffDescriptor):  # pyright: ignore[reportUnnecessaryIsInstance]
        raise ValueError("descriptor must be a DiffDescriptor")
    checked_axis = _require_axis(axis, "axis")
    if checked_axis == "path":
        return descriptor.primary_path
    if checked_axis == "path_size":
        return f"{descriptor.primary_path}|{descriptor.size_bucket}"
    if checked_axis == "path_scope":
        return f"{descriptor.primary_path}|{descriptor.scope_bucket}"
    return f"{_primary_dir(descriptor.primary_path)}|{descriptor.scope_bucket}"


def describe_unified_diff(
    patch_diff: str,
    *,
    axis: NicheAxis = "path_scope",
    max_primary_paths: int = 2,
) -> DiffDescriptor:
    """Extract a deterministic DiffDescriptor from a standard unified diff.

    Assumes standard git diff default `a/` and `b/` path prefixes. Splits lines
    strictly on LF/CRLF (never Unicode line separators), treats `diff --git`
    headers as provisional until reconciled with explicit `rename`/`copy` and
    `---`/`+++` headers, and prefers the active file record's reconciled path
    on `Binary files ... differ` lines.
    """
    if type(patch_diff) is not str:
        raise ValueError("patch_diff must be a str")
    checked_axis = _require_axis(axis, "axis")
    max_primary = _require_int(max_primary_paths, "max_primary_paths", minimum=1)

    churn_by_path: dict[str, int] = {}
    has_record = False
    in_git_record = False
    git_old: str | None = None
    git_new: str | None = None
    rename_from: str | None = None
    rename_to: str | None = None
    header_old: str | None = None
    header_new: str | None = None
    seen_old_header = False
    seen_new_header = False
    binary_path: str | None = None
    seen_binary = False
    record_churn = 0
    in_binary_patch = False
    old_remaining = 0
    new_remaining = 0

    def flush_record() -> None:
        nonlocal has_record, in_git_record, git_old, git_new
        nonlocal rename_from, rename_to, header_old, header_new
        nonlocal seen_old_header, seen_new_header, binary_path, seen_binary
        nonlocal record_churn, in_binary_patch, old_remaining, new_remaining

        if has_record:
            resolved: str | None = None
            if rename_to is not None:
                resolved = rename_to
            elif seen_old_header or seen_new_header:
                resolved = header_new if header_new is not None else header_old
            elif binary_path is not None:
                resolved = binary_path
            elif rename_from is not None:
                resolved = rename_from
            elif git_new is not None:
                resolved = git_new
            elif git_old is not None:
                resolved = git_old

            if resolved is not None:
                churn_by_path[resolved] = churn_by_path.get(resolved, 0) + record_churn

        has_record = False
        in_git_record = False
        git_old = None
        git_new = None
        rename_from = None
        rename_to = None
        header_old = None
        header_new = None
        seen_old_header = False
        seen_new_header = False
        binary_path = None
        seen_binary = False
        record_churn = 0
        in_binary_patch = False
        old_remaining = 0
        new_remaining = 0

    binary_min_len = len(_BINARY_FILES_PREFIX) + len(_BINARY_FILES_SUFFIX)

    for line in _split_diff_lines(patch_diff):
        if line.startswith("diff --git "):
            flush_record()
            git_old, git_new = _split_git_diff_header(line[len("diff --git ") :])
            has_record = True
            in_git_record = True
            continue

        if in_binary_patch:
            continue

        if old_remaining > 0 or new_remaining > 0:
            if line.startswith("+"):
                if has_record:
                    record_churn += 1
                if new_remaining > 0:
                    new_remaining -= 1
                continue
            if line.startswith("-"):
                if has_record:
                    record_churn += 1
                if old_remaining > 0:
                    old_remaining -= 1
                continue
            if line.startswith("\\"):
                continue
            if line.startswith(" ") or line == "":
                if old_remaining > 0:
                    old_remaining -= 1
                if new_remaining > 0:
                    new_remaining -= 1
                continue
            # Non-hunk structural line ends the hunk early.
            old_remaining = 0
            new_remaining = 0

        if line.startswith("rename from "):
            has_record = True
            rename_from = _normalize_diff_path(line[len("rename from ") :], expected_prefix="")
            continue

        if line.startswith("rename to "):
            has_record = True
            rename_to = _normalize_diff_path(line[len("rename to ") :], expected_prefix="")
            continue

        if line.startswith("copy from "):
            has_record = True
            rename_from = _normalize_diff_path(line[len("copy from ") :], expected_prefix="")
            continue

        if line.startswith("copy to "):
            has_record = True
            rename_to = _normalize_diff_path(line[len("copy to ") :], expected_prefix="")
            continue

        if line == "GIT binary patch":
            in_binary_patch = True
            continue

        if (
            len(line) > binary_min_len
            and line.startswith(_BINARY_FILES_PREFIX)
            and line.endswith(_BINARY_FILES_SUFFIX)
        ):
            body = line[len(_BINARY_FILES_PREFIX) : -len(_BINARY_FILES_SUFFIX)]
            if in_git_record and not seen_binary:
                seen_binary = True
                if (
                    rename_to is None
                    and rename_from is None
                    and git_new is None
                    and git_old is None
                ):
                    binary_path = _parse_binary_files_line(body)
            else:
                flush_record()
                has_record = True
                seen_binary = True
                binary_path = _parse_binary_files_line(body)
            continue

        if line.startswith("--- "):
            if has_record and (
                not in_git_record
                or seen_old_header
                or seen_new_header
                or seen_binary
                or record_churn > 0
            ):
                flush_record()
            has_record = True
            header_old = _normalize_diff_path(line[4:], expected_prefix="a/")
            seen_old_header = True
            continue

        if line.startswith("+++ "):
            if has_record and (seen_new_header or seen_binary or record_churn > 0):
                flush_record()
            has_record = True
            header_new = _normalize_diff_path(line[4:], expected_prefix="b/")
            seen_new_header = True
            continue

        hunk_match = _HUNK_HEADER_RE.match(line)
        if hunk_match is not None:
            old_remaining = int(hunk_match.group(2)) if hunk_match.group(2) is not None else 1
            new_remaining = int(hunk_match.group(4)) if hunk_match.group(4) is not None else 1
            continue

        # Fallback for minimal synthetic unified diffs without `@@` hunk headers.
        if has_record and (line.startswith("+") or line.startswith("-")):
            record_churn += 1

    flush_record()

    touched_paths = tuple(sorted(churn_by_path))
    ranked_paths = sorted(touched_paths, key=lambda p: (-churn_by_path[p], p))
    primary_path = ranked_paths[0] if ranked_paths else _EMPTY_PATH
    primary_paths = tuple(ranked_paths[:max_primary])
    churn_lines = sum(churn_by_path.values())
    size_bucket = _size_bucket_for_churn(churn_lines)
    scope_bucket = _scope_bucket_for_file_count(len(touched_paths))

    if checked_axis == "path":
        niche_key = primary_path
    elif checked_axis == "path_size":
        niche_key = f"{primary_path}|{size_bucket}"
    elif checked_axis == "path_scope":
        niche_key = f"{primary_path}|{scope_bucket}"
    else:
        niche_key = f"{_primary_dir(primary_path)}|{scope_bucket}"

    return DiffDescriptor(
        touched_paths=touched_paths,
        primary_path=primary_path,
        churn_lines=churn_lines,
        size_bucket=size_bucket,
        scope_bucket=scope_bucket,
        niche_key=niche_key,
        primary_paths=primary_paths,
    )


@dataclass(frozen=True)
class NicheEntry:
    """Verified elite occupying a single structural niche in the archive.

    `niche_key` must match `descriptor.niche_key`. `offspring_improvements`
    counts verified improving children spawned from this elite; multiple
    improvements per selection (for example from parallel fan-out) are allowed,
    so `offspring_improvements` may exceed `selections`, and UCB parent scoring
    clamps the derived empirical success rate `offspring_improvements /
    (selections + 1)` to `[0.0, 1.0]`.
    """

    attempt_id: str
    niche_key: str
    metric: float
    parent_attempt_id: str | None
    descriptor: DiffDescriptor
    selections: int = 0
    offspring_improvements: int = 0
    step_added: int = 0

    def __post_init__(self) -> None:
        _require_nonempty_str(self.attempt_id, "attempt_id")
        _require_nonempty_str(self.niche_key, "niche_key")
        metric = _require_finite_float(self.metric, "metric")
        object.__setattr__(self, "metric", metric)
        if self.parent_attempt_id is not None:
            _require_nonempty_str(self.parent_attempt_id, "parent_attempt_id")
        if not isinstance(self.descriptor, DiffDescriptor):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise ValueError("descriptor must be a DiffDescriptor")
        if self.niche_key != self.descriptor.niche_key:
            raise ValueError(
                f"entry.niche_key {self.niche_key!r} does not match "
                f"descriptor.niche_key {self.descriptor.niche_key!r}"
            )
        _require_int(self.selections, "selections", minimum=0)
        _require_int(self.offspring_improvements, "offspring_improvements", minimum=0)
        _require_int(self.step_added, "step_added", minimum=0)


@dataclass(frozen=True)
class InsertResult:
    """Outcome of attempting to insert a verified candidate into a NicheArchive."""

    accepted: bool
    replaced_attempt_id: str | None
    niche_key: str
    is_global_best: bool
    reason: str

    def __post_init__(self) -> None:
        _require_bool(self.accepted, "accepted")
        if self.replaced_attempt_id is not None:
            _require_nonempty_str(self.replaced_attempt_id, "replaced_attempt_id")
        _require_nonempty_str(self.niche_key, "niche_key")
        _require_bool(self.is_global_best, "is_global_best")
        _require_nonempty_str(self.reason, "reason")


def _best_sort_key(entry: NicheEntry, direction: Direction) -> tuple[float, int, str]:
    metric_key = entry.metric if direction == "minimize" else -entry.metric
    return (metric_key, entry.step_added, entry.attempt_id)


def _metric_sort_value(metric: float, direction: Direction) -> float:
    return metric if direction == "minimize" else -metric


def _improvement_threshold(incumbent_metric: float, config: NicheConfig) -> float:
    return max(config.min_delta, abs(incumbent_metric) * config.noise_floor_ratio)


def _strictly_improves(
    candidate_metric: float,
    reference_metric: float,
    *,
    direction: Direction,
    config: NicheConfig,
) -> bool:
    threshold = _improvement_threshold(reference_metric, config)
    if direction == "minimize":
        return candidate_metric < reference_metric - threshold
    return candidate_metric > reference_metric + threshold


def _is_worse_than(
    candidate_metric: float,
    baseline_metric: float,
    *,
    direction: Direction,
) -> bool:
    if direction == "minimize":
        return candidate_metric > baseline_metric
    return candidate_metric < baseline_metric


def _reject_nonfinite_json_constant(constant: str) -> object:
    raise ValueError(f"non-finite JSON numeric constant is forbidden: {constant!r}")


def _reject_duplicate_json_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON object key: {key!r}")
        result[key] = value
    return result


def _validate_entry_for_axis(entry: NicheEntry, axis: NicheAxis) -> None:
    if entry.niche_key != entry.descriptor.niche_key:
        raise ValueError(
            f"entry.niche_key {entry.niche_key!r} does not match "
            f"descriptor.niche_key {entry.descriptor.niche_key!r}"
        )
    expected_key = compute_niche_key(entry.descriptor, axis)
    if entry.niche_key != expected_key:
        raise ValueError(
            f"entry.niche_key {entry.niche_key!r} does not match archive axis "
            f"{axis!r} (expected {expected_key!r})"
        )


def _require_exact_keys(
    obj: object,
    expected_keys: frozenset[str],
    label: str,
) -> dict[str, object]:
    if type(obj) is not dict:
        raise ValueError(f"{label} must be a JSON object")
    typed = cast(dict[object, object], obj)
    keys: set[str] = set()
    for key in typed:
        if type(key) is not str:
            raise ValueError(f"{label} keys must be strings")
        keys.add(key)
    missing = expected_keys - keys
    extra = keys - expected_keys
    if missing:
        raise ValueError(f"{label} missing required keys: {sorted(missing)}")
    if extra:
        raise ValueError(f"{label} contains unexpected keys: {sorted(extra)}")
    return cast(dict[str, object], typed)


def _require_str_list(obj: object, label: str) -> tuple[str, ...]:
    if type(obj) is not list:
        raise ValueError(f"{label} must be a JSON list")
    items: list[str] = []
    for item in cast(list[object], obj):
        items.append(_require_nonempty_str(item, f"{label} item"))
    return tuple(items)


@dataclass(frozen=True)
class NicheArchive:
    """Immutable MAP-Elites frontier archive with deterministic UCB parent selection."""

    direction: Direction = "minimize"
    baseline_metric: float | None = None
    config: NicheConfig = field(default_factory=NicheConfig)
    entries: Mapping[str, NicheEntry] = field(default_factory=lambda: _FrozenMapping({}))
    seen_attempt_ids: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        _require_direction(self.direction, "direction")
        if self.baseline_metric is not None:
            baseline = _require_finite_float(self.baseline_metric, "baseline_metric")
            object.__setattr__(self, "baseline_metric", baseline)
        if not isinstance(self.config, NicheConfig):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise ValueError("config must be a NicheConfig")
        if not isinstance(self.entries, Mapping):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise ValueError("entries must be a Mapping[str, NicheEntry]")

        normalized_entries: dict[str, NicheEntry] = {}
        active_attempt_ids: set[str] = set()
        for raw_key, entry in sorted(self.entries.items(), key=lambda kv: str(kv[0])):
            key = _require_nonempty_str(raw_key, "entries key")
            if not isinstance(entry, NicheEntry):  # pyright: ignore[reportUnnecessaryIsInstance]
                raise ValueError("entries values must be NicheEntry instances")
            if entry.niche_key != key:
                raise ValueError(
                    f"entries key {key!r} does not match entry.niche_key {entry.niche_key!r}"
                )
            _validate_entry_for_axis(entry, self.config.axis)
            if entry.attempt_id in active_attempt_ids:
                raise ValueError(f"duplicate active attempt_id in archive: {entry.attempt_id!r}")
            active_attempt_ids.add(entry.attempt_id)
            normalized_entries[key] = entry

        if len(normalized_entries) > self.config.max_niches:
            raise ValueError(
                f"archive has {len(normalized_entries)} entries, exceeding "
                f"config.max_niches={self.config.max_niches}"
            )

        if not isinstance(self.seen_attempt_ids, frozenset):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise ValueError("seen_attempt_ids must be a frozenset[str]")
        checked_seen: set[str] = set()
        for aid in cast(frozenset[object], self.seen_attempt_ids):
            checked_seen.add(_require_nonempty_str(aid, "seen_attempt_ids entry"))
        checked_seen.update(active_attempt_ids)

        object.__setattr__(self, "entries", _FrozenMapping(normalized_entries))
        object.__setattr__(self, "seen_attempt_ids", frozenset(checked_seen))

    @property
    def total_selections(self) -> int:
        return sum(entry.selections for entry in self.entries.values())

    def global_best(self) -> NicheEntry | None:
        """Return the deterministic global best elite across all niches."""
        if not self.entries:
            return None
        return min(self.entries.values(), key=lambda e: _best_sort_key(e, self.direction))

    def get_by_attempt_id(self, attempt_id: str) -> NicheEntry | None:
        """Look up an active elite by attempt_id, or return None if absent."""
        _require_nonempty_str(attempt_id, "attempt_id")
        for entry in self.entries.values():
            if entry.attempt_id == attempt_id:
                return entry
        return None

    def insert(
        self,
        entry: NicheEntry,
        *,
        allow_worse_than_baseline: bool = False,
    ) -> tuple[NicheArchive, InsertResult]:
        """Return `(next_archive, InsertResult)` without mutating this archive."""
        if not isinstance(entry, NicheEntry):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise ValueError("entry must be a NicheEntry")
        _require_bool(allow_worse_than_baseline, "allow_worse_than_baseline")
        _validate_entry_for_axis(entry, self.config.axis)

        if entry.attempt_id in self.seen_attempt_ids:
            return (
                self,
                InsertResult(
                    accepted=False,
                    replaced_attempt_id=None,
                    niche_key=entry.niche_key,
                    is_global_best=False,
                    reason="duplicate_attempt",
                ),
            )

        if (
            self.baseline_metric is not None
            and not allow_worse_than_baseline
            and _is_worse_than(entry.metric, self.baseline_metric, direction=self.direction)
        ):
            return (
                self,
                InsertResult(
                    accepted=False,
                    replaced_attempt_id=None,
                    niche_key=entry.niche_key,
                    is_global_best=False,
                    reason="worse_than_baseline",
                ),
            )

        existing = self.entries.get(entry.niche_key)
        if existing is not None:
            if not _strictly_improves(
                entry.metric,
                existing.metric,
                direction=self.direction,
                config=self.config,
            ):
                return (
                    self,
                    InsertResult(
                        accepted=False,
                        replaced_attempt_id=None,
                        niche_key=entry.niche_key,
                        is_global_best=False,
                        reason="below_improvement_threshold",
                    ),
                )
            next_entries = dict(self.entries)
            next_entries[entry.niche_key] = entry
            next_archive = NicheArchive(
                direction=self.direction,
                baseline_metric=self.baseline_metric,
                config=self.config,
                entries=next_entries,
                seen_attempt_ids=self.seen_attempt_ids | {entry.attempt_id},
            )
            return (
                next_archive,
                InsertResult(
                    accepted=True,
                    replaced_attempt_id=existing.attempt_id,
                    niche_key=entry.niche_key,
                    is_global_best=(next_archive.global_best() == entry),
                    reason="replaced_incumbent",
                ),
            )

        if len(self.entries) < self.config.max_niches:
            next_entries = dict(self.entries)
            next_entries[entry.niche_key] = entry
            next_archive = NicheArchive(
                direction=self.direction,
                baseline_metric=self.baseline_metric,
                config=self.config,
                entries=next_entries,
                seen_attempt_ids=self.seen_attempt_ids | {entry.attempt_id},
            )
            return (
                next_archive,
                InsertResult(
                    accepted=True,
                    replaced_attempt_id=None,
                    niche_key=entry.niche_key,
                    is_global_best=(next_archive.global_best() == entry),
                    reason="new_niche",
                ),
            )

        best = self.global_best()
        non_best = [
            item
            for item in self.entries.values()
            if best is None or item.niche_key != best.niche_key
        ]
        if not non_best:
            return (
                self,
                InsertResult(
                    accepted=False,
                    replaced_attempt_id=None,
                    niche_key=entry.niche_key,
                    is_global_best=False,
                    reason="archive_full",
                ),
            )

        worst = max(non_best, key=lambda e: _best_sort_key(e, self.direction))
        if not _strictly_improves(
            entry.metric,
            worst.metric,
            direction=self.direction,
            config=self.config,
        ):
            return (
                self,
                InsertResult(
                    accepted=False,
                    replaced_attempt_id=None,
                    niche_key=entry.niche_key,
                    is_global_best=False,
                    reason="archive_full",
                ),
            )

        next_entries = dict(self.entries)
        del next_entries[worst.niche_key]
        next_entries[entry.niche_key] = entry
        next_archive = NicheArchive(
            direction=self.direction,
            baseline_metric=self.baseline_metric,
            config=self.config,
            entries=next_entries,
            seen_attempt_ids=self.seen_attempt_ids | {entry.attempt_id},
        )
        return (
            next_archive,
            InsertResult(
                accepted=True,
                replaced_attempt_id=worst.attempt_id,
                niche_key=entry.niche_key,
                is_global_best=(next_archive.global_best() == entry),
                reason="evicted_worst_niche",
            ),
        )

    def record_selection(self, attempt_id: str, *, count: int = 1) -> NicheArchive:
        """Increment an active elite's selection counter, returning a new archive.

        If `attempt_id` is unknown, superseded, or evicted (not currently active
        in `self.entries`), returns `self` unchanged.
        """
        _require_nonempty_str(attempt_id, "attempt_id")
        delta = _require_int(count, "count", minimum=1)
        target = self.get_by_attempt_id(attempt_id)
        if target is None:
            return self
        updated = replace(target, selections=target.selections + delta)
        next_entries = dict(self.entries)
        next_entries[updated.niche_key] = updated
        return NicheArchive(
            direction=self.direction,
            baseline_metric=self.baseline_metric,
            config=self.config,
            entries=next_entries,
            seen_attempt_ids=self.seen_attempt_ids,
        )

    def record_offspring_outcome(
        self,
        parent_attempt_id: str,
        *,
        improved: bool,
    ) -> NicheArchive:
        """Record whether a child spawned from `parent_attempt_id` improved.

        If `improved` is `False` or `parent_attempt_id` is unknown, superseded,
        or evicted (not currently active in `self.entries`), returns `self`
        unchanged. Multiple improving offspring per selection (for example from
        parallel fan-out) are allowed; UCB parent scoring clamps the derived
        empirical success rate `offspring_improvements / (selections + 1)` to
        `[0.0, 1.0]`.
        """
        _require_nonempty_str(parent_attempt_id, "parent_attempt_id")
        did_improve = _require_bool(improved, "improved")
        if not did_improve:
            return self
        target = self.get_by_attempt_id(parent_attempt_id)
        if target is None:
            return self
        updated = replace(target, offspring_improvements=target.offspring_improvements + 1)
        next_entries = dict(self.entries)
        next_entries[updated.niche_key] = updated
        return NicheArchive(
            direction=self.direction,
            baseline_metric=self.baseline_metric,
            config=self.config,
            entries=next_entries,
            seen_attempt_ids=self.seen_attempt_ids,
        )

    def _rank_fitness_by_attempt(self) -> dict[str, float]:
        """Compute tie-aware rank-normalized fitness in [0.0, 1.0] across active elites."""
        active = list(self.entries.values())
        total = len(active)
        if total == 0:
            return {}
        if total == 1:
            return {active[0].attempt_id: 1.0}

        ordered = sorted(
            active,
            key=lambda e: (_metric_sort_value(e.metric, self.direction), e.attempt_id),
        )
        fitness: dict[str, float] = {}
        idx = 0
        while idx < total:
            end = idx + 1
            metric_val = _metric_sort_value(ordered[idx].metric, self.direction)
            while (
                end < total
                and _metric_sort_value(ordered[end].metric, self.direction) == metric_val
            ):
                end += 1
            avg_rank = (idx + end - 1) / 2.0
            score = 1.0 - (avg_rank / (total - 1))
            for pos in range(idx, end):
                fitness[ordered[pos].attempt_id] = score
            idx = end
        return fitness

    def select_parents(
        self,
        count: int,
        *,
        seed_step: int = 0,
        exclude_attempt_ids: frozenset[str] = frozenset(),
        reserve_global_best: bool = True,
    ) -> tuple[NicheEntry, ...]:
        """Deterministically select up to `count` distinct parent elites via UCB diversity.

        Combines tie-aware rank fitness in `[0.0, 1.0]`, UCB exploration term,
        and empirical offspring success bonus `min(1.0, offspring_improvements /
        (selections + 1))`, breaking ties via SHA-256 over `seed_step:attempt_id`.
        """
        requested = _require_int(count, "count", minimum=0)
        step = _require_int(seed_step, "seed_step", minimum=0)
        if not isinstance(exclude_attempt_ids, frozenset):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise ValueError("exclude_attempt_ids must be a frozenset[str]")
        for excluded in cast(frozenset[object], exclude_attempt_ids):
            if type(excluded) is not str:
                raise ValueError("exclude_attempt_ids entries must be strings")
            _require_valid_utf8_str(excluded, "exclude_attempt_ids entry")
        reserve_best = _require_bool(reserve_global_best, "reserve_global_best")

        if requested == 0 or not self.entries:
            return ()

        eligible = [
            entry for entry in self.entries.values() if entry.attempt_id not in exclude_attempt_ids
        ]
        if not eligible:
            return ()

        selected: list[NicheEntry] = []
        selected_ids: set[str] = set()

        if reserve_best:
            best = self.global_best()
            if best is not None and best.attempt_id not in exclude_attempt_ids:
                selected.append(best)
                selected_ids.add(best.attempt_id)

        remaining_slots = requested - len(selected)
        if remaining_slots <= 0:
            return tuple(selected)

        rank_fitness = self._rank_fitness_by_attempt()
        log_term = log(self.total_selections + 2)

        def ucb_key(entry: NicheEntry) -> tuple[float, str, str]:
            fitness = rank_fitness[entry.attempt_id]
            curiosity = self.config.exploration_c * sqrt(log_term / (entry.selections + 1))
            offspring_bonus = min(1.0, entry.offspring_improvements / (entry.selections + 1))
            total_score = fitness + curiosity + offspring_bonus
            tie_hash = _sha256_hex(f"{step}:{entry.attempt_id}")
            return (-total_score, tie_hash, entry.attempt_id)

        candidates = [entry for entry in eligible if entry.attempt_id not in selected_ids]
        candidates.sort(key=ucb_key)
        selected.extend(candidates[:remaining_slots])
        return tuple(selected)

    def lineage_summary(self) -> dict[str, object]:
        """Return a fresh, mutation-safe summary dictionary of the current frontier."""
        best = self.global_best()
        ordered = sorted(self.entries.values(), key=lambda e: _best_sort_key(e, self.direction))
        niches_by_metric: list[dict[str, object]] = [
            {
                "niche_key": entry.niche_key,
                "attempt_id": entry.attempt_id,
                "metric": entry.metric,
                "parent_attempt_id": entry.parent_attempt_id,
                "selections": entry.selections,
                "offspring_improvements": entry.offspring_improvements,
                "step_added": entry.step_added,
                "primary_path": entry.descriptor.primary_path,
                "churn_lines": entry.descriptor.churn_lines,
                "size_bucket": entry.descriptor.size_bucket,
                "scope_bucket": entry.descriptor.scope_bucket,
            }
            for entry in ordered
        ]
        return {
            "niche_count": len(self.entries),
            "global_best_metric": best.metric if best is not None else None,
            "global_best_attempt_id": best.attempt_id if best is not None else None,
            "total_selections": self.total_selections,
            "niches_by_metric": niches_by_metric,
        }

    def to_dict(self) -> dict[str, object]:
        """Serialize the archive losslessly to a canonical JSON-compatible dictionary."""
        return {
            "version": ARCHIVE_SCHEMA_VERSION,
            "direction": self.direction,
            "baseline_metric": self.baseline_metric,
            "config": {
                "axis": self.config.axis,
                "max_niches": self.config.max_niches,
                "noise_floor_ratio": self.config.noise_floor_ratio,
                "min_delta": self.config.min_delta,
                "exploration_c": self.config.exploration_c,
            },
            "entries": [
                {
                    "attempt_id": entry.attempt_id,
                    "niche_key": entry.niche_key,
                    "metric": entry.metric,
                    "parent_attempt_id": entry.parent_attempt_id,
                    "selections": entry.selections,
                    "offspring_improvements": entry.offspring_improvements,
                    "step_added": entry.step_added,
                    "descriptor": {
                        "touched_paths": list(entry.descriptor.touched_paths),
                        "primary_path": entry.descriptor.primary_path,
                        "primary_paths": list(entry.descriptor.primary_paths),
                        "churn_lines": entry.descriptor.churn_lines,
                        "size_bucket": entry.descriptor.size_bucket,
                        "scope_bucket": entry.descriptor.scope_bucket,
                        "niche_key": entry.descriptor.niche_key,
                    },
                }
                for _, entry in sorted(self.entries.items(), key=lambda kv: kv[0])
            ],
            "seen_attempt_ids": sorted(self.seen_attempt_ids),
        }

    def to_json(self) -> str:
        """Serialize the archive losslessly to canonical deterministic JSON."""
        return json.dumps(self.to_dict(), sort_keys=True, allow_nan=False, separators=(",", ":"))

    @classmethod
    def from_json(cls, raw: str) -> NicheArchive:
        """Deserialize and strictly validate a version-1 NicheArchive JSON payload."""
        if type(raw) is not str:
            raise ValueError("raw payload must be a str")
        try:
            decoded: object = json.loads(
                raw,
                parse_constant=_reject_nonfinite_json_constant,
                object_pairs_hook=_reject_duplicate_json_keys,
            )
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON payload: {exc}") from exc
        return cls.from_dict(decoded)

    @classmethod
    def from_dict(cls, decoded: object) -> NicheArchive:
        """Deserialize and strictly validate a version-1 NicheArchive mapping."""
        root = _require_exact_keys(decoded, _TOP_LEVEL_KEYS, "archive")
        version = _require_int(root["version"], "version", minimum=1)
        if version != ARCHIVE_SCHEMA_VERSION:
            raise ValueError(
                f"unsupported archive schema version {version} (expected {ARCHIVE_SCHEMA_VERSION})"
            )

        direction = _require_direction(root["direction"], "direction")
        raw_baseline = root["baseline_metric"]
        baseline_metric = (
            None if raw_baseline is None else _require_finite_float(raw_baseline, "baseline_metric")
        )

        raw_config = _require_exact_keys(root["config"], _CONFIG_KEYS, "config")
        config = NicheConfig(
            axis=_require_axis(raw_config["axis"], "config.axis"),
            max_niches=_require_int(raw_config["max_niches"], "config.max_niches", minimum=1),
            noise_floor_ratio=_require_finite_float(
                raw_config["noise_floor_ratio"],
                "config.noise_floor_ratio",
                minimum=0.0,
            ),
            min_delta=_require_finite_float(
                raw_config["min_delta"],
                "config.min_delta",
                minimum=0.0,
            ),
            exploration_c=_require_finite_float(
                raw_config["exploration_c"],
                "config.exploration_c",
                minimum=0.0,
            ),
        )

        raw_entries = root["entries"]
        if type(raw_entries) is not list:
            raise ValueError("entries must be a JSON list")

        entries_map: dict[str, NicheEntry] = {}
        active_attempt_ids: set[str] = set()
        for idx, raw_entry in enumerate(cast(list[object], raw_entries)):
            entry_obj = _require_exact_keys(raw_entry, _ENTRY_KEYS, f"entries[{idx}]")
            desc_obj = _require_exact_keys(
                entry_obj["descriptor"],
                _DESCRIPTOR_KEYS,
                f"entries[{idx}].descriptor",
            )
            descriptor = DiffDescriptor(
                touched_paths=_require_str_list(
                    desc_obj["touched_paths"],
                    f"entries[{idx}].descriptor.touched_paths",
                ),
                primary_path=_require_nonempty_str(
                    desc_obj["primary_path"],
                    f"entries[{idx}].descriptor.primary_path",
                ),
                churn_lines=_require_int(
                    desc_obj["churn_lines"],
                    f"entries[{idx}].descriptor.churn_lines",
                    minimum=0,
                ),
                size_bucket=_require_size_bucket(
                    desc_obj["size_bucket"],
                    f"entries[{idx}].descriptor.size_bucket",
                ),
                scope_bucket=_require_scope_bucket(
                    desc_obj["scope_bucket"],
                    f"entries[{idx}].descriptor.scope_bucket",
                ),
                niche_key=_require_nonempty_str(
                    desc_obj["niche_key"],
                    f"entries[{idx}].descriptor.niche_key",
                ),
                primary_paths=_require_str_list(
                    desc_obj["primary_paths"],
                    f"entries[{idx}].descriptor.primary_paths",
                ),
            )
            raw_parent = entry_obj["parent_attempt_id"]
            parent_attempt_id = (
                None
                if raw_parent is None
                else _require_nonempty_str(raw_parent, f"entries[{idx}].parent_attempt_id")
            )
            entry = NicheEntry(
                attempt_id=_require_nonempty_str(
                    entry_obj["attempt_id"],
                    f"entries[{idx}].attempt_id",
                ),
                niche_key=_require_nonempty_str(
                    entry_obj["niche_key"],
                    f"entries[{idx}].niche_key",
                ),
                metric=_require_finite_float(entry_obj["metric"], f"entries[{idx}].metric"),
                parent_attempt_id=parent_attempt_id,
                descriptor=descriptor,
                selections=_require_int(
                    entry_obj["selections"],
                    f"entries[{idx}].selections",
                    minimum=0,
                ),
                offspring_improvements=_require_int(
                    entry_obj["offspring_improvements"],
                    f"entries[{idx}].offspring_improvements",
                    minimum=0,
                ),
                step_added=_require_int(
                    entry_obj["step_added"],
                    f"entries[{idx}].step_added",
                    minimum=0,
                ),
            )
            if entry.niche_key in entries_map:
                raise ValueError(f"duplicate niche_key in entries: {entry.niche_key!r}")
            if entry.attempt_id in active_attempt_ids:
                raise ValueError(f"duplicate attempt_id in entries: {entry.attempt_id!r}")
            entries_map[entry.niche_key] = entry
            active_attempt_ids.add(entry.attempt_id)

        seen_list = _require_str_list(root["seen_attempt_ids"], "seen_attempt_ids")
        seen_set = frozenset(seen_list)
        if len(seen_set) != len(seen_list):
            raise ValueError("seen_attempt_ids must not contain duplicates")
        missing_active = active_attempt_ids - seen_set
        if missing_active:
            raise ValueError(
                f"seen_attempt_ids missing active attempt_ids: {sorted(missing_active)}"
            )

        return cls(
            direction=direction,
            baseline_metric=baseline_metric,
            config=config,
            entries=entries_map,
            seen_attempt_ids=seen_set,
        )


__all__ = [
    "ARCHIVE_SCHEMA_VERSION",
    "DiffDescriptor",
    "Direction",
    "InsertResult",
    "NicheArchive",
    "NicheAxis",
    "NicheConfig",
    "NicheEntry",
    "ScopeBucket",
    "SizeBucket",
    "compute_niche_key",
    "describe_unified_diff",
]
