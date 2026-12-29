"""Deterministic policy search over caller-supplied evaluations, not promotion evidence.

There was no policy archive writer at 0801e14. This module owns its v1 JSONL
snapshot: a count/checksum header followed by canonical PolicyRecord rows.
Pack profiles are caller-defined specialist labels. The single-metric diff niches
in core.map_elites cannot represent global tradeoffs between policies
occupying the same cell.
"""

from __future__ import annotations

import hashlib
import io
import math
import os
import random
import stat
import tempfile
from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, field_validator

from swarmlab.contracts.hashing import canonical_json_bytes
from swarmlab.rsi import _bounded

_MAX_ROWS = 4096
_MAX_LINE = 128 * 1024
_MAX_BYTES = 16 * 1024 * 1024

type Bounds = Mapping[str, tuple[int | float, int | float]]
type Niche = tuple[str, Literal["fast", "deep"], Literal["cheap", "expensive"]]


class PolicyRecord(BaseModel):
    """An evaluation. Larger scores and smaller costs and turn counts win."""

    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False, frozen=True)
    policy: dict[str, JsonValue]
    score: int | float
    cost_usd: int | float = Field(ge=0)
    mean_turns: int | float = Field(ge=0)
    pack_profile: str = Field(min_length=1)

    @field_validator("score", "cost_usd", "mean_turns")
    @classmethod
    def canonical_metric(cls, value: int | float) -> int | float:
        """Give numerically equal metrics one encoding without rounding large ints."""
        return int(value) if isinstance(value, float) and value.is_integer() else value

    def dominates(self, other: PolicyRecord) -> bool:
        return (
            self.score >= other.score
            and self.cost_usd <= other.cost_usd
            and self.mean_turns <= other.mean_turns
            and (
                self.score > other.score
                or self.cost_usd < other.cost_usd
                or self.mean_turns < other.mean_turns
            )
        )


def _check_path(path: Path) -> None:
    if any(part.is_symlink() for part in (*path.parents, path)):
        raise ValueError("refusing symlink in policy archive path")
    if path.exists() and not path.is_file():
        raise ValueError("expected a regular policy archive file")


class PolicyArchive:
    """Retain distinct evaluations, deriving independent Pareto and MAP-Elites views.

    At 4096 rows or 16 MiB of rows, new entries exceeding capacity raise
    ValueError. Each row is limited to 128 KiB. Save the full snapshot, then
    start a new archive seeded with selected frontier or niche records that
    leave room for the next batch. There is no automatic eviction.
    """

    def __init__(self) -> None:
        self._rows: dict[bytes, PolicyRecord] = {}
        self._size = 0

    def add(self, record: PolicyRecord | Mapping[str, object]) -> bool:
        """Snapshot one evaluation; return False only for a canonical duplicate."""
        raw = record.model_dump() if isinstance(record, PolicyRecord) else record
        row = PolicyRecord.model_validate(raw)
        encoded = canonical_json_bytes(row) + b"\n"
        if encoded in self._rows:
            return False
        if (
            len(self._rows) >= _MAX_ROWS
            or len(encoded) > _MAX_LINE
            or self._size + len(encoded) > _MAX_BYTES
        ):
            raise ValueError("policy archive row or size limit exceeded")
        self._rows[encoded] = row
        self._size += len(encoded)
        return True

    def records(self) -> tuple[PolicyRecord, ...]:
        """Best score first, then cheapest, fastest, then canonical row bytes."""
        ordered = sorted(
            self._rows.items(),
            key=lambda item: (-item[1].score, item[1].cost_usd, item[1].mean_turns, item[0]),
        )
        return tuple(row.model_copy(deep=True) for _, row in ordered)

    def pareto_frontier(self) -> tuple[PolicyRecord, ...]:
        """Every dominator sorts before its subject. Keep distinct exact metric ties."""
        front: list[PolicyRecord] = []
        for row in self.records():
            if not any(elite.dominates(row) for elite in front):
                front.append(row)
        return tuple(front)

    def elites(self, *, cheap_usd: float, fast_turns: float) -> dict[Niche, PolicyRecord]:
        """Best per pack and resource cell. Both cutoffs are inclusive."""
        for cutoff in (cheap_usd, fast_turns):
            if (
                type(cutoff) not in (int, float)
                or (type(cutoff) is float and not math.isfinite(cutoff))
                or cutoff < 0
            ):
                raise ValueError("expected finite nonnegative niche cutoffs")
        cells: dict[Niche, PolicyRecord] = {}
        for row in self.records():
            key: Niche = (
                row.pack_profile,
                "fast" if row.mean_turns <= fast_turns else "deep",
                "cheap" if row.cost_usd <= cheap_usd else "expensive",
            )
            cells.setdefault(key, row)
        return cells

    def _snapshot(self) -> bytes:
        body = b"".join(sorted(self._rows))
        header = {
            "policy_archive": 1,
            "count": len(self._rows),
            "sha256": hashlib.sha256(body).hexdigest(),
        }
        return canonical_json_bytes(header) + b"\n" + body

    def save(self, path: Path) -> None:
        """Sync data and rename in an existing directory; use a single writer.

        Concurrent read-modify-write cycles can overwrite each other's additions.
        """
        _check_path(path)
        fd, temp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
        try:
            with _bounded.regular(fd, "wb") as handle:
                handle.write(self._snapshot())
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp, path)
        except BaseException:
            Path(temp).unlink(missing_ok=True)
            raise
        fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

    @classmethod
    def load(cls, path: Path) -> PolicyArchive:
        """Fail closed even on whole-line truncation, duplicate keys or altered metrics."""
        _check_path(path)
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        archive = cls()
        with _bounded.regular(fd, "rb") as handle:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise ValueError("expected a regular policy archive file")
            if os.fstat(fd).st_size > _MAX_BYTES + _MAX_LINE:
                raise ValueError("policy archive exceeds size limit")
            data = handle.read(_MAX_BYTES + _MAX_LINE + 1)
        if len(data) > _MAX_BYTES + _MAX_LINE:
            raise ValueError("policy archive exceeds size limit")
        stream = io.BytesIO(data)
        header = stream.readline(_MAX_LINE + 1)
        if not header.endswith(b"\n") or len(header) > _MAX_LINE:
            raise ValueError("missing or invalid policy archive header")
        while line := stream.readline(_MAX_LINE + 1):
            if len(line) > _MAX_LINE or not line.endswith(b"\n"):
                raise ValueError("oversized or truncated policy archive row")
            try:
                if not archive.add(_bounded.loads(line)):
                    raise ValueError("duplicate row")
            except (ValueError, RecursionError, OverflowError) as exc:
                raise ValueError(f"invalid policy archive line {len(archive._rows) + 2}") from exc
        # Exact comparison also rejects duplicate JSON keys and changes in row order.
        if data != archive._snapshot():
            raise ValueError("invalid policy archive encoding, count or checksum")
        return archive


def _rng(seed: int) -> random.Random:
    if type(seed) is not int:
        raise ValueError("expected an integer seed")
    return random.Random(seed)


def _validate(policy: Mapping[str, object], bounds: Bounds) -> None:
    for key, pair in bounds.items():
        if key not in policy or type(pair) is not tuple or len(pair) != 2:
            raise ValueError(f"invalid bounds for {key}")
        value = policy[key]
        low, high = pair
        if (
            not isinstance(value, (int, float))
            or type(value) not in (bool, int, float)
            or type(low) is not type(value)
            or type(high) is not type(value)
            or (type(value) is float and not all(map(math.isfinite, (low, high, value))))
            or not low <= value <= high
        ):
            raise ValueError(f"expected matching types and inclusive bounds for {key}")


def mutate(policy: Mapping[str, object], bounds: Bounds, *, seed: int) -> dict[str, object]:
    """Perturb a nonempty subset of bounded keys, or copy if bounds are empty.

    Endpoints must match the parameter type. Flip selected variable booleans;
    step numeric values by up to one fifth of the range (at least one unit
    for variable integers), clamping to inclusive bounds. Fixed keys stay put.
    """
    _validate(policy, bounds)
    rng = _rng(seed)
    child = deepcopy(dict(policy))
    if not bounds:
        return child
    for key in rng.sample(sorted(bounds), rng.randint(1, len(bounds))):
        low, high = bounds[key]
        if low == high:
            continue
        value = policy[key]
        if isinstance(value, bool):
            child[key] = not value
            continue
        assert isinstance(value, (int, float))
        direction = 1 if value == low else -1 if value == high else rng.choice((-1, 1))
        if isinstance(low, int) and isinstance(high, int):
            step = rng.randint(1, max(1, (high - low) // 5))
        else:
            # Divide first: high - low may overflow across opposite extremes.
            step = (high / 5 - low / 5) * rng.random()
        child[key] = min(high, max(low, value + direction * step))
    return child


def crossover(
    left: Mapping[str, object], right: Mapping[str, object], bounds: Bounds, *, seed: int
) -> dict[str, object]:
    """Uniform crossover on bounded fields; all other fields come from the left."""
    if left.keys() != right.keys() or any(type(left[k]) is not type(right[k]) for k in left):
        raise ValueError("parent keys and types must match")
    _validate(left, bounds)
    _validate(right, bounds)
    rng = _rng(seed)
    child = deepcopy(dict(left))
    for key in sorted(bounds):
        if rng.getrandbits(1):
            child[key] = right[key]
    return child
