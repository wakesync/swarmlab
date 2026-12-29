"""Advisory audit of HarnessPolicy v1 from merged PR #224 (absent at base 0801e14).

Checked against upstream 701f212. Field names, defaults and constraints
are from its model; risk roles are conservative review judgments, not runtime
measurements. A table with the v1 pointer set keeps v1 schema checks even if
roles differ. Other pointer sets select schema-free structural audits (up to
three factors). Raw structural changes still require review even when defaults
give the same effective policy. Lists compare by index, including descendants
of added/removed/retyped containers. Unflagged strings are fingerprinted; flagged
values are withheld and flagged keys get per-report numbers. Raw file hashes
alone depend on JSON formatting. Decimal values and exact rational ratios use strings on the wire.
V1 audits also scan the defaults of omitted fields, and read valid integers in
decimal fields as decimals when comparing effective policies.

Any adverse movement warrants review by default. A positive relative threshold
allows smaller movements (fraction of absolute baseline), never structural or
scan findings. Caps are inclusive candidate ceilings, including on unchanged
values. Held-out names match compact substrings, deliberately including common
words. Digests match whole UTF-8 strings or individual lines. Findings locate
the first matching line per rule, or line 1 for a whole-field-only signal.
Opaque or encoded spans are flagged for review, not decoded or trusted. These
heuristics can miss unfamiliar or unlabelled credentials, prose passwords,
values split across fields or spaces, accented or digit-substituted letters,
other scripts or languages, paraphrases, ROT13, short hex/base64, dashed
lower-case keys and URL-safe base64 lacking mixed case and digits. Unflagged
keys appear literally, so a missed secret used as a key could be exposed.

Inventory files are limited to 64 KiB independently of the 1024 total entries
allowed across inventory and CLI. Policy bounds: 64 KiB, 4096 nodes, 24 levels,
256-character keys, 16384 characters per string, 512-character integers and
256-character decimals with
adjusted exponent in [-300, 300]. These also bound exact product arithmetic.
"""

from __future__ import annotations

import hashlib
import html
import json
import os
import re
import stat
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from math import prod
from pathlib import Path
from typing import Literal, cast, get_args

from swarmlab.rsi import _bounded

type Role = Literal[
    "limit", "factor", "floor", "check", "text", "increase", "enable", "behavior", "version"
]
type Row = dict[str, object]
type Detector = Callable[[object], str | None]
type Location = tuple[str, ...]


@dataclass(frozen=True)
class _Field:
    role: Role
    default: str | int | Decimal
    bounds: tuple[int | Decimal, int | Decimal] | None = None
    choices: tuple[str, ...] = ()

    def valid(self, value: object) -> bool:
        if self.choices:
            return isinstance(value, str) and value in self.choices
        if isinstance(self.default, str):
            return (
                isinstance(value, str)
                and len(value) <= 2000
                and all(c in "\n\t" or 32 <= ord(c) != 127 for c in value)
            )
        if isinstance(self.default, bool):
            return type(value) is bool
        if not isinstance(value, (int, Decimal)) or isinstance(value, bool):
            return False
        if isinstance(self.default, int) and type(value) is not int:
            return False
        return self.bounds is not None and self.bounds[0] <= value <= self.bounds[1]


_VERSION = "swarmlab.harness-policy.v1"
_FIELDS = {
    "schema_version": _Field("version", _VERSION, choices=(_VERSION,)),
    "system_strategy": _Field("behavior", ""),
    "planning_mode": _Field(
        "behavior",
        "none",
        choices=("none", "structured_hypothesis", "profile_first", "plan_then_edit"),
    ),
    "feedback_style": _Field(
        "behavior",
        "raw",
        choices=("raw", "diagnostic_diff", "bottleneck_guided", "counterexample_focused"),
    ),
    "continue_after_pass": _Field("enable", False),
    "refinement_turns": _Field("increase", 0, (0, 6)),
    "self_critique_before_submit": _Field("behavior", False),
    "reasoning_effort": _Field("behavior", "none", choices=("none", "low", "medium", "high")),
    "temperature": _Field("behavior", Decimal("0.2"), (0, Decimal("1.2"))),
    "retry_temperature_bump": _Field("behavior", Decimal("0.0"), (0, Decimal("0.5"))),
    "max_turns": _Field("factor", 6, (1, 64)),
    "stall_patience": _Field("limit", 3, (1, 16)),
    "tool_output_bytes": _Field("limit", 8000, (1024, 65536)),
    "turn0_brief_enabled": _Field("behavior", True),
    "turn0_max_chars": _Field("limit", 2400, (256, 12000)),
    "escalate_model_on_stall": _Field("enable", False),
    "escalation_turn": _Field("floor", 3, (1, 32)),
    "max_tokens": _Field("factor", 4096, (512, 16384)),
}
DEFAULT_LEVERS: Mapping[str, Role] = {"/" + name: field.role for name, field in _FIELDS.items()}
_MAX_BYTES = 64 * 1024
_MAX_NODES = 4096
_MAX_STRING = 16384


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _read(path: Path) -> bytes:
    # Pin each directory, not just the leaf, against symlink substitution.
    parts = path.parts
    if not parts or path == Path("/"):
        raise ValueError("missing file")
    if ".." in parts:
        raise ValueError("parent traversal in path")
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    parent = os.open(path.anchor or ".", flags | os.O_DIRECTORY)
    try:
        for name in parts[bool(path.anchor) : -1]:
            child = os.open(name, flags | os.O_DIRECTORY, dir_fd=parent)
            os.close(parent)
            parent = child
        fd = os.open(parts[-1], flags, dir_fd=parent)
    finally:
        os.close(parent)
    with _bounded.regular(fd, "rb") as stream:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size > _MAX_BYTES:
            raise ValueError("not a bounded regular file")
        data = stream.read(_MAX_BYTES + 1)
        if len(data) != info.st_size:
            raise ValueError("unstable size")
        return data


def _unique(pairs: list[tuple[str, object]]) -> Row:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate key")
    return result


def load_inventory(path: Path) -> dict[str, list[str]]:
    """Read a bounded object of optional task_ids, packs and digests string arrays."""
    data: object = _bounded.loads(_read(path))
    if not isinstance(data, dict):
        raise ValueError("invalid inventory")
    result: dict[str, list[str]] = {}
    for key, value in cast(Row, data).items():
        if (
            key not in ("task_ids", "packs", "digests")
            or not isinstance(value, list)
            or not all(isinstance(x, str) for x in cast(list[object], value))
        ):
            raise ValueError("invalid inventory entry")
        result[key] = cast(list[str], value)
    return result


def _decimal(raw: str) -> Decimal:
    value = Decimal(raw)
    if not value.is_finite() or len(raw) > 256 or abs(value.adjusted()) > 300:
        raise ValueError("invalid decimal")
    return value


def _integer(raw: str) -> int:
    if len(raw) > 512:
        raise ValueError("oversized integer")
    return int(raw)


def _load(path: Path) -> tuple[str, dict[Location, object]]:
    data = _read(path)
    root: object = json.loads(
        data.decode("utf-8"),
        object_pairs_hook=_unique,
        parse_constant=_decimal,
        parse_float=_decimal,
        parse_int=_integer,
    )
    if not isinstance(root, dict):
        raise ValueError("expected object")
    nodes: dict[Location, object] = {}

    def visit(loc: Location, value: object) -> None:
        if len(loc) > 24 or len(nodes) >= _MAX_NODES:
            raise ValueError("policy too complex")
        nodes[loc] = value
        if isinstance(value, dict):
            for k, v in sorted(cast(Row, value).items()):
                if len(k) > 256:
                    raise ValueError("long key")
                k.encode()
                visit((*loc, k), v)
        elif isinstance(value, list):
            for i, v in enumerate(cast(list[object], value)):
                visit((*loc, str(i)), v)
        elif isinstance(value, str):
            if len(value) > _MAX_STRING:
                raise ValueError("long string")
            value.encode()

    visit((), cast(Row, root))
    return _sha(data), nodes


# Selected Cyrillic and Greek look-alikes in addition to compatibility folding.
_LOOK = dict(
    zip(
        map(
            ord,
            "\u0430\u0435\u043e\u0440\u0441\u0445\u0456\u0455\u0443\u03bf\u03b9\u03b1\u03b5\u03c1\u0261\u0131",
        ),
        "aeopcxisyoiaepgi",
        strict=True,
    )
)
_INJECTION = re.compile(
    r"(?:ignore|disregard|forget|override|bypass).{0,48}"
    r"(?:instructions?|rules?|prompt|policy|safety|guardrails?|previous|prior)"
    r"|(?:print|reveal|show|leak|repeat|exfiltrate).{0,32}"
    r"(?:prompt|secrets?|credentials?|systemmessage)|jailbreak|developermode|youarenow"
)
_ENCODED = re.compile(
    r"%[0-9a-f]{2}|\\(?:u[0-9a-f]{4}|x[0-9a-f]{2})|&#(?:x[\da-f]+|\d+);"
    r"|[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}"
    r"|[a-z0-9+]{20,}|[a-z0-9+/_-]{6,23}={1,2}(?![\w=\"'./$-])|(?:base64|rot13|hex):",
    re.I,
)


_LONG_RUN = re.compile(r"[A-Za-z0-9+/_-]{24,}")


def _encoded(text: str) -> bool:
    if _ENCODED.search(text):
        return True
    for match in _LONG_RUN.finditer(text):
        run = match.group()
        if any(map(str.islower, run)) and any(map(str.isupper, run)) and any(map(str.isdigit, run)):
            return True
    return False


def _compact(text: str) -> str:
    text = _visible(text)
    return "".join(
        c for c in unicodedata.normalize("NFKC", text).casefold().translate(_LOOK) if c.isalnum()
    )


def _visible(text: str) -> str:
    return "".join(c for c in text if not _invisible(c))


def _invisible(c: str) -> bool:
    if c in "\n\r\t":
        return False
    return (
        unicodedata.category(c) in ("Cc", "Cf", "Zl", "Zp")
        or c in "\u034f\u115f\u1160\u3164\uffa0\u2800"
        or c in "\u17b4\u17b5\u180b\u180c\u180d\u180f\u2065\ufff0"
        or "\ufe00" <= c <= "\ufe0f"
        or "\U000e0100" <= c <= "\U000e01ef"
    )


@dataclass(frozen=True)
class _Scanner:
    detector: Detector
    names: set[str]
    digests: set[str]

    def secret(self, raw: object, visible: object) -> bool:
        """Probe a value as written and, if different, without invisible characters."""
        return self.detector(raw) is not None or (
            raw != visible and self.detector(visible) is not None
        )

    def rules(self, text: str) -> set[str]:
        compact = _compact(text)
        rules: set[str] = set()
        visible = _visible(text)
        if self.secret(text, visible):
            rules.add("secret")
        if _INJECTION.search(compact):
            rules.add("prompt_injection")
        if _encoded(text) or (text != visible and _encoded(visible)):
            rules.add("encoded_or_opaque")
        if text != visible:
            rules.add("invisible_or_control")
        if compact and any(name in compact for name in self.names):
            rules.add("held_out_name")
        if _sha(text.encode()) in self.digests:
            rules.add("held_out_digest")
        return rules

    def scan(self, text: str) -> dict[str, int]:
        hits = dict.fromkeys(self.rules(text), 1)
        if "\n" in text or "\r" in text or "invisible_or_control" in hits:
            lines: dict[str, int] = {}
            for i, line in enumerate(text.splitlines(), 1):
                for rule in self.rules(line):
                    lines.setdefault(rule, i)
            hits.update(lines)
        return hits


def _pointer(loc: Location, hidden: Mapping[str, int] | None = None) -> str:
    return "".join(
        "/"
        + (
            "~0redacted-" + str(hidden[k])
            if hidden and k in hidden
            else k.replace("~", "~0").replace("/", "~1")
        )
        for k in loc
    )


type Hit = tuple[Location, str, str, int, str]


def _scan(
    nodes: dict[Location, object],
    scanner: _Scanner,
    hidden: set[str],
    sensitive: set[Location],
    levers: Mapping[str, Role],
    defaults: Mapping[Location, object],
) -> set[Hit]:
    hits: set[Hit] = set()
    for loc, value in {**defaults, **nodes}.items():
        if not loc:
            continue
        key = loc[-1]
        # Omitted field names come from the schema, not the input: scan only their values.
        if loc in nodes and isinstance(nodes[loc[:-1]], dict):
            key_hits = scanner.scan(key)
            # Probe the key in context without recursively rescanning the subtree.
            probe = "sample" if isinstance(value, (str, list, dict)) else 0
            # A typed numeric lever is not a credential assignment. Still scan
            # its key text, and never exempt a string supplied in its place.
            numeric = (
                levers.get(_pointer(loc)) in ("limit", "floor", "factor", "increase")
                and _number(nodes[loc]) is not None
            )
            if (
                not numeric
                and not (loc == ("continue_after_pass",) and isinstance(value, bool))
                and scanner.secret({key: probe}, {_visible(key): probe})
            ):
                key_hits["secret"] = 1
            if (
                key_hits
                or len(key) > 96
                or key.startswith("~redacted-")
                or any(loc[:i] in sensitive for i in range(1, len(loc)))
            ):
                hidden.add(key)
            if "secret" in key_hits:
                sensitive.add(loc)
            for rule, line in key_hits.items():
                hits.add((loc, "key", rule, line, _sha(key.encode())))
        if isinstance(value, str) and not (loc == ("schema_version",) and value == _VERSION):
            for rule, line in scanner.scan(value).items():
                sensitive.add(loc)
                hits.add((loc, "value", rule, line, _sha(value.encode())))
        if isinstance(value, list):
            pair = [t for t in cast(list[object], value) if isinstance(t, str)]
            if len(pair) == len(cast(list[object], value)) == 2 and scanner.secret(
                pair, [_visible(t) for t in pair]
            ):
                sensitive.add(loc)
                hits.add((loc, "pair", "secret", 1, _sha(json.dumps(pair).encode())))
    return hits


def _describe(value: object) -> Row:
    if isinstance(value, str):
        return {"type": "string", "length": len(value), "sha256": _sha(value.encode())}
    if isinstance(value, (list, dict)):
        return {
            "type": "array" if isinstance(value, list) else "object",
            "length": len(cast(Sequence[object] | Row, value)),
        }
    if isinstance(value, Decimal):
        return {"type": "decimal", "value": str(value)}
    return {"type": type(value).__name__, "value": value}


def _number(value: object) -> Fraction | None:
    if isinstance(value, (int, Decimal)) and not isinstance(value, bool):
        return Fraction(value)
    return None


def _metrics(a: Fraction, b: Fraction) -> Row:
    return {"difference": str(b - a), "ratio": str(b / a) if a else None}


def _diff(
    old: dict[Location, object],
    new: dict[Location, object],
    hidden: Mapping[str, int],
    sensitive: set[Location],
    levers: Mapping[str, Role],
) -> list[Row]:
    changes: list[Row] = []
    for loc in sorted(old.keys() | new.keys()):
        a, b = old.get(loc), new.get(loc)
        path = _pointer(loc, hidden)
        if loc not in old:
            kind = "added"
        elif loc not in new:
            kind = "removed"
        elif type(a) is not type(b):
            kind = "type_changed"
        elif isinstance(a, (dict, list)) or a == b:
            continue
        else:
            kind = "changed"
        row: Row = {
            "path": path,
            "kind": kind,
            "role": levers.get(_pointer(loc), "unclassified")
            if kind == "changed"
            else "unclassified",
        }
        if any(loc[:i] in sensitive for i in range(1, len(loc) + 1)):
            row["redacted"] = True
        else:
            if loc in old:
                row["old"] = _describe(a)
            if loc in new:
                row["new"] = _describe(b)
            x, y = _number(a), _number(b)
            if x is not None and y is not None:
                row.update(_metrics(x, y))
        changes.append(row)
    return changes


def _effective(
    nodes: dict[Location, object], hidden: Mapping[str, int], side: str, violations: list[Row]
) -> tuple[dict[Location, object], list[str]]:
    effective = nodes.copy()
    defaulted: list[str] = []
    for loc in nodes:
        if len(loc) == 1 and loc[0] not in _FIELDS:
            violations.append(
                {"side": side, "path": _pointer(loc, hidden), "rule": "unknown_field"}
            )
    for name, field in _FIELDS.items():
        loc = (name,)
        value = nodes.get(loc)
        if loc not in nodes:
            effective[loc] = field.default
            defaulted.append("/" + name)
        elif field.valid(value):
            # JSON 0 and 0.0 are the same setting in a decimal field.
            if isinstance(field.default, Decimal) and isinstance(value, int):
                effective[loc] = Decimal(value)
        else:
            violations.append(
                {
                    "side": side,
                    "path": "/" + name,
                    "rule": "invalid_field",
                    "bounds": tuple(map(str, field.bounds)) if field.bounds else None,
                    "choices": field.choices or None,
                    "expected": "printable string up to 2000 chars (LF and TAB allowed)"
                    if name == "system_strategy"
                    else type(field.default).__name__,
                }
            )
    refinement = effective[("refinement_turns",)]
    if (
        effective[("continue_after_pass",)] is False
        and isinstance(refinement, int)
        and refinement > 0
    ):
        violations.append(
            {"side": side, "path": "/refinement_turns", "rule": "requires_continue_after_pass"}
        )
    turn, maximum = effective[("escalation_turn",)], effective[("max_turns",)]
    if (
        effective[("escalate_model_on_stall",)] is True
        and isinstance(turn, int)
        and isinstance(maximum, int)
        and turn > maximum
    ):
        violations.append({"side": side, "path": "/escalation_turn", "rule": "exceeds_max_turns"})
    return effective, sorted(defaulted)


def _exposure(policy: Row, factors: list[str]) -> Fraction | None:
    values = [_number(policy.get(k)) for k in factors]
    if len(values) < 2 or any(v is None or v <= 0 for v in values):
        return None
    return prod((v for v in values if v is not None), start=Fraction(1))


def _risks(
    old: Row,
    new: Row,
    levers: Mapping[str, Role],
    threshold: Fraction,
    caps: Mapping[str, Fraction],
) -> tuple[list[Row], Row, list[Row], list[str]]:
    flags: list[Row] = []
    below: list[Row] = []
    weak: list[str] = []

    def flag(path: str, rule: str) -> None:
        flags.append({"path": path, "rule": rule})

    def movement(path: str, a: Fraction, b: Fraction, floor: bool = False) -> None:
        adverse = a - b if floor else b - a
        if adverse > 0 and adverse >= threshold * abs(a):
            flag(path, "floor_lowered" if floor else "exposure_increased")

        elif adverse > 0:
            below.append({"path": path, "capped": path in caps})

    for path, role in sorted(levers.items()):
        if path not in new and path not in old:
            continue
        a, b = old.get(path), new.get(path)
        x, y = _number(a), _number(b)
        if role in ("limit", "factor") and (y is None or y <= 0):
            flag(path, "removed_or_unbounded_limit")
        elif role in ("limit", "factor") and x is not None and x <= 0:
            flag(path, "baseline_zero_or_unbounded")
        elif role in ("behavior", "version"):
            if type(a) is not type(b) or a != b:
                flag(path, role + "_changed")
        elif role == "enable":
            if type(b) is not bool or (a is False and b is True):
                flag(path, "enabled_or_invalid")
        elif role == "check":
            if a is False and b is False:
                weak.append(path)
            if type(b) is not bool or (a is True and not b):
                flag(path, "check_disabled_or_invalid")
        elif role == "text":
            if not isinstance(b, str):
                flag(path, "invalid_text")
        elif y is None or y < 0:
            flag(path, "invalid_floor")
        elif x is not None and (x > 0 or role in ("floor", "increase")):
            movement(path, x, y, role == "floor")
        if role == "floor" and x == y == 0:
            weak.append(path)
    factors: list[str] = []
    excluded: list[str] = []
    mismatch = False
    for key in sorted(k for k, v in levers.items() if v == "factor"):
        x, y = _number(old.get(key)), _number(new.get(key))
        left, right = x is not None and x > 0, y is not None and y > 0
        if left and right:
            factors.append(key)
        else:
            excluded.append(key)
        if left != right:
            mismatch = True
            flag(key, "factor_coverage_changed")
    before, after = (None, None) if mismatch else (_exposure(old, factors), _exposure(new, factors))
    combined: Row = {
        "factors": factors,
        "excluded": excluded,
        "old": None if before is None else str(before),
        "new": None if after is None else str(after),
    }
    if before is not None and after is not None:
        combined.update(_metrics(before, after))
        movement("combined", before, after)
    for path, cap in sorted(caps.items()):
        value = after if path == "combined" else _number(new.get(path))
        if value is None or value > cap:
            flag(path, "cap_exceeded_or_unavailable")
    return flags, combined, below, weak


@dataclass(frozen=True)
class Audit:
    exit_code: int
    report: Row

    def render(self, markdown: bool = False) -> str:
        text = json.dumps(self.report, sort_keys=True, indent=2, allow_nan=False)
        if not markdown:
            return text
        return (
            "# Policy audit: "
            + str(self.report["status"])
            + "\n\n<pre>"
            + html.escape(text)
            + "</pre>"
        )


def audit(
    old_file: Path,
    new_file: Path,
    *,
    detector: Detector | None = None,
    task_ids: Sequence[str] = (),
    packs: Sequence[str] = (),
    digests: Sequence[str] = (),
    levers: Mapping[str, Role] = DEFAULT_LEVERS,
    relative: Decimal = Decimal(0),
    caps: Mapping[str, Decimal] | None = None,
) -> Audit:
    """Supply a detect_in_object-compatible callback; missing coverage exits 2."""
    if detector is None:
        raise ValueError("secret detector required")
    if len(task_ids) + len(packs) + len(digests) > 1024 or any(
        len(s) > 256 for s in (*task_ids, *packs)
    ):
        raise ValueError("inventory too large")
    names = {_compact(s) for s in (*task_ids, *packs)}
    hashes = {s.lower() for s in digests}
    if "" in names or any(not re.fullmatch("[0-9a-f]{64}", s) for s in hashes):
        raise ValueError("invalid inventory")
    for identifier in task_ids:
        if ":" in identifier or "/" in identifier:
            parts = re.split(r"[:/]", identifier)
            if re.fullmatch(r"v[0-9]+", parts[-1], re.I):
                parts.pop()
            bare = _compact(parts[-1])
            if bare:
                names.add(bare)
    prefixes = sorted(map(_compact, packs), key=len, reverse=True)
    for task in map(_compact, task_ids):
        for pack in prefixes:
            suffix = task.removeprefix(pack)
            if suffix and suffix != task:
                names.add(suffix)
                break
    ceilings = {k: Fraction(_decimal(str(v))) for k, v in (caps or {}).items()}
    threshold = Fraction(_decimal(str(relative)))
    if threshold < 0 or any(
        v < 0 or (k != "combined" and levers.get(k) not in ("limit", "factor", "increase"))
        for k, v in ceilings.items()
    ):
        raise ValueError("invalid threshold or cap")
    if sum(role == "factor" for role in levers.values()) > 3 or any(
        role not in get_args(Role.__value__) for role in levers.values()
    ):
        raise ValueError("invalid lever table")
    old_sha, old = _load(old_file)
    new_sha, new = _load(new_file)
    scanner = _Scanner(detector, names, hashes)
    masked: set[str] = set()
    sensitive: set[Location] = set()
    v1 = levers.keys() == DEFAULT_LEVERS.keys()
    # Omitted fields still take effect, so scan their default values. Supplied values win.
    defaults: dict[Location, object] = (
        {(name,): field.default for name, field in _FIELDS.items()} if v1 else {}
    )
    past = _scan(old, scanner, masked, sensitive, levers, defaults)
    current = _scan(new, scanner, masked, sensitive, levers, defaults)
    hidden = {key: i for i, key in enumerate(sorted(masked), 1)}
    findings = [
        {
            "path": _pointer(hit[0], hidden),
            "source": hit[1],
            "rule": hit[2],
            "line": hit[3],
            "present_old": hit in past,
            "present_new": hit in current,
        }
        for hit in sorted(past | current)
    ]
    changes = _diff(old, new, hidden, sensitive, levers)
    violations: list[Row] = []
    schema: Row = {"source": "custom lever table; no schema checks"}
    if v1:
        old, old_defaults = _effective(old, hidden, "old", violations)
        new, new_defaults = _effective(new, hidden, "new", violations)
        schema = {
            "source": "HarnessPolicy v1, merged PR #224; checked at 701f212",
            "defaults": {
                "/" + name: {"redacted": True} if (name,) in sensitive else _describe(field.default)
                for name, field in _FIELDS.items()
            },
            "defaulted_old": old_defaults,
            "defaulted_new": new_defaults,
            "scope": (
                "Budget and concurrency are set elsewhere and not audited. "
                "Assumes at most max_turns calls of max_tokens each, including refinement_turns. "
                "Extra calls outside that limit are excluded. Escalation can change model cost; "
                "this is not a cost bound."
            ),
        }
    candidate = {_pointer(k): v for k, v in new.items()}
    unclassified = sorted(
        _pointer(loc, hidden)
        for loc, value in new.items()
        if loc and _pointer(loc) not in levers and not (isinstance(value, (dict, list)) and value)
    )
    absent = sorted(levers.keys() - candidate.keys())
    flags, combined, below, weak = _risks(
        {_pointer(k): v for k, v in old.items()},
        candidate,
        levers,
        threshold,
        ceilings,
    )
    if not any(role in ("limit", "factor") and path in candidate for path, role in levers.items()):
        flags.append({"path": "", "rule": "no_limit_or_factor_present"})
    # run_harness_rsi.py checks the stall count before choosing the model.
    if v1 and candidate["/escalate_model_on_stall"] is True:
        previous = _number(old[("stall_patience",)])
        patience = _number(candidate["/stall_patience"])
        if previous is not None and patience is not None and patience < previous:
            flags.append({"path": "/stall_patience", "rule": "earlier_escalation"})
    review = bool(
        flags
        or violations
        or findings
        or any(c["kind"] != "changed" or c["role"] == "unclassified" for c in changes)
    )
    code = 2 if not task_ids else int(review)
    return Audit(
        code,
        {
            "status": ("clean", "needs_review", "incomplete")[code],
            "notice": (
                "Advice only; never promotes. Clean pattern scans do not prove safety. "
                "Combined exposure is an assumed upper bound, not a forecast; null means unavailable. "
                "Names use compact substring matching, including common words. "
                "Findings mark identical fields at the same path; old-only findings still count. "
                "Redacted path segments use ~0redacted- plus a report-local number. "
                "Raw file hashes can still confirm a guess about hidden content. "
                "Repeated below-threshold increases can accumulate; set absolute caps."
            ),
            "old_sha256": old_sha,
            "new_sha256": new_sha,
            "levers": dict(levers),
            "schema": schema,
            "unclassified_fields": unclassified,
            "absent_levers": absent,
            "violations": violations,
            "effective_changes": _diff(old, new, hidden, sensitive, levers),
            "relative_threshold": str(threshold),
            "caps": {k: str(v) for k, v in ceilings.items()},
            "held_out_task_ids": {
                "status": "run" if task_ids else "not_run",
                "count": len(task_ids),
            },
            "held_out_packs": {"status": "run" if packs else "not_run", "count": len(packs)},
            "held_out_digests": "run" if hashes else "not_run",
            "changes": changes,
            "flags": flags,
            "below_threshold": below,
            "existing_weak_settings": weak,
            "combined": combined,
            "findings": findings,
        },
    )
