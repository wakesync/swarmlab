"""Decode Quint ITF from memory and check membership in a transition relation."""

import json
import re
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import Protocol, TypeGuard, cast

type Snapshot = Mapping[str, object]


@dataclass(frozen=True)
class Record:
    fields: frozenset[tuple[str, object]]


@dataclass(frozen=True)
class Map:
    entries: frozenset[tuple[object, object]]


def _unique(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON key")
    return result


def _array(value: object) -> TypeGuard[list[object]]:
    return isinstance(value, list)


def _record(value: object) -> TypeGuard[dict[str, object]]:
    return isinstance(value, dict) and all(
        isinstance(k, str) for k in cast(dict[object, object], value)
    )


def _decode(raw: object) -> object:
    # Tag scalars too: Python would otherwise equate True with the integer 1.
    if isinstance(raw, (bool, str, int)):
        return (type(raw), raw)
    if _array(raw):
        return (list, tuple(map(_decode, raw)))
    if not _record(raw):
        raise ValueError("invalid ITF value")
    if not any(k.startswith("#") for k in raw):
        return Record(frozenset((k, _decode(v)) for k, v in raw.items()))
    if len(raw) != 1:
        raise ValueError("mixed ITF tags")
    tag, value = next(iter(raw.items()))
    if tag == "#bigint" and isinstance(value, str) and re.fullmatch(r"-?(0|[1-9][0-9]*)", value):
        return (int, int(value))
    if _array(value):
        if tag == "#tup":
            return (tuple, tuple(map(_decode, value)))
        if tag == "#set":
            items = frozenset(map(_decode, value))
            if len(items) == len(value):
                return items
        if tag == "#map":
            entries: dict[object, object] = {}
            for pair in value:
                if not _array(pair) or len(pair) != 2:
                    raise ValueError("invalid map pair")
                key = _decode(pair[0])
                if key in entries:
                    raise ValueError("duplicate map key")
                entries[key] = _decode(pair[1])
            return Map(frozenset(entries.items()))
    raise ValueError(f"invalid ITF tag or payload: {tag}")


def load_itf_trace(text: str) -> tuple[Snapshot, ...]:
    doc: object = json.loads(text, object_pairs_hook=_unique)
    if not _record(doc):
        raise ValueError("expected object")
    names, rows = doc.get("vars"), doc.get("states")
    if not _array(names) or not _array(rows):
        raise ValueError("missing ITF vars/states")

    if (
        not names
        or not rows
        or not all(isinstance(k, str) and k and not k.startswith("#") for k in names)
        or len(set(names)) != len(names)
    ):
        raise ValueError("empty trace or invalid variables")
    result: list[Snapshot] = []
    for i, row in enumerate(rows):
        if not _record(row) or set(row) - {"#meta"} != set(names):
            raise ValueError(f"step {i}: variable mismatch")
        result.append({k: _decode(row[k]) for k in names if isinstance(k, str)})
    return tuple(result)


class StateMachine[S, A](Protocol):
    def initial(self) -> S: ...
    def actions(self, state: S) -> Iterable[A]: ...
    def step(self, state: S, action: A) -> S: ...
    def project(self, state: S) -> Snapshot:
        """Return named variables as JSON-compatible ITF values."""
        ...


def _diff(expected: Snapshot, actual: Snapshot, prefix: str = "") -> Iterator[str]:
    for key in sorted(expected.keys() | actual.keys()):
        left, right = expected.get(key), actual.get(key)
        if left == right:
            continue
        if isinstance(left, Record) and isinstance(right, Record):
            yield from _diff(dict(left.fields), dict(right.fields), prefix + key + ".")
        else:
            yield f"{prefix}{key}: expected {left!r}, got {right!r}"


def replay_itf_trace[S, A](
    machine: StateMachine[S, A], text: str, *, visit: Callable[[S], object] | None = None
) -> S:
    """Quint emits states, not choices. Try enabled actions, never hydrate from the trace.

    Projection must expose the complete state (no hidden nondeterminism).
    """

    def match_step(i: int, expected: Snapshot, candidates: Iterable[S]) -> S:
        differences: list[list[str]] = []
        for candidate in candidates:
            actual = {k: _decode(v) for k, v in machine.project(candidate).items()}
            diff = list(_diff(expected, actual))
            if not diff:
                return candidate
            differences.append(diff)
        else:
            detail = "; ".join(min(differences, key=len, default=["no enabled actions"]))
            raise ValueError(f"step {i}: {detail}")

    state: S = machine.initial()
    for i, expected in enumerate(load_itf_trace(text)):
        candidates: Iterable[S] = (
            (state,) if not i else (machine.step(state, a) for a in machine.actions(state))
        )
        state = match_step(i, expected, candidates)
        if visit is not None:
            visit(state)
    return state
