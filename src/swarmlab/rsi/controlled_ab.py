"""Offline paired trials. The executor is a trusted Witness adapter, not a solver.

problem_pack is a body-free frozen lock manifest (problem and Witness identities).
Digests detect corruption, not authorship: authenticate receipts before replay.
AUPC holds the last incumbent to cap; before first verification use the declared
common baseline. Ratios are Y/X, with non-strict bounds at actual censor times.
"""

import contextlib
import hashlib
import json
import math
import os
import secrets
from collections.abc import Callable, Generator, Iterable
from fractions import Fraction
from pathlib import Path
from typing import Annotated, Any, Literal, Never

from pydantic import BaseModel, ConfigDict, Field

from swarmlab.contracts.models import MetricDirection
from swarmlab.rsi import _bounded

MAX_EVENTS = 50000
MAX_SEEDS = 4096
MAX_BYTES = 16 * 1024 * 1024
BoundedInt = Annotated[int, Field(ge=-(2**63), le=2**63 - 1)]
type Row = dict[str, Any]
AXES = ("cost_usd", "tokens", "witness_calls", "wall_seconds")
CURVES = ("cost_usd", "witness_calls")


def canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value: object) -> str:
    return hashlib.sha256(canonical(value).encode()).hexdigest()


class Frozen(BaseModel):
    model_config = ConfigDict(
        revalidate_instances="always", strict=True, extra="forbid", frozen=True, allow_inf_nan=False
    )


class Pack(Frozen):
    problem: str = Field(min_length=1)
    witness: str = Field(min_length=1)
    content_sha256: str = Field(pattern="^[a-f0-9]{64}$")


class Design(Frozen):
    arm_x: str = Field(min_length=1)
    arm_y: str = Field(min_length=1)
    problem_pack: Pack
    pack_lock_sha256: str
    seeds: tuple[BoundedInt, ...] = Field(min_length=1, max_length=MAX_SEEDS)
    max_cost_usd: float = Field(gt=0)
    max_tokens: BoundedInt = Field(gt=0)
    max_wall_seconds: float = Field(gt=0)
    max_witness_calls: BoundedInt = Field(gt=0)
    baseline: float = Field(ge=0)

    def check(self) -> None:
        if (
            self.arm_x == self.arm_y
            or len(set(self.seeds)) != len(self.seeds)
            or self.pack_lock_sha256 != digest(self.problem_pack.model_dump())
        ):
            raise ValueError("invalid pairing or pack lock")


class Event(Frozen):
    seed: BoundedInt
    arm: str
    pack_lock_sha256: str
    step: BoundedInt = Field(ge=0)
    cost_usd: float = Field(ge=0)
    tokens: BoundedInt = Field(ge=0)
    witness_calls: BoundedInt = Field(ge=0)
    wall_seconds: float = Field(ge=0)
    verified_score: float | None = Field(ge=0)
    verified: bool
    receipt_id: str = Field(min_length=1)
    failure: Literal["budget_exhausted", "verifier_reject", "timeout", "infra_error"] | None = None


class Trace(Frozen):
    design: Design
    events: tuple[Event, ...] = Field(max_length=MAX_EVENTS)


type ArmExecutor = Callable[[Design, int, str], Iterable[Event]]


def _groups(trace: Trace) -> dict[tuple[int, str], list[Event]]:
    d = trace.design
    d.check()
    groups: dict[tuple[int, str], list[Event]] = {
        (s, a): [] for s in d.seeds for a in (d.arm_x, d.arm_y)
    }
    seen: set[str] = set()
    for e in trace.events:
        key = e.seed, e.arm
        if (
            key not in groups
            or e.pack_lock_sha256 != d.pack_lock_sha256
            or not e.receipt_id.strip()
        ):
            raise ValueError("foreign event")
        if e.receipt_id in seen:
            raise ValueError("duplicate receipt")
        seen.add(e.receipt_id)
        if e.failure == "verifier_reject" and not e.witness_calls:
            raise ValueError("missing witness call")
        rows = groups[key]
        prev = rows[-1] if rows else None
        if prev and e.step <= prev.step:
            raise ValueError("duplicate or reversed step")
        if e.verified and (
            e.verified_score is None
            or e.witness_calls <= (prev.witness_calls if prev else 0)
            or e.failure
        ):
            raise ValueError("invalid verification")
        for k in AXES:
            if not (getattr(prev, k, 0) <= getattr(e, k) <= getattr(d, "max_" + k)):
                raise ValueError("invalid cumulative budget")
        rows.append(e)
    if not all(groups.values()):
        raise ValueError("missing arm observation")
    return groups


def run(d: Design, execute: ArmExecutor) -> Trace:
    """Adapter enforces caps and reports terminal failures as observations."""
    d.check()
    events: list[Event] = []
    for i, s in enumerate(d.seeds):
        arms = (d.arm_x, d.arm_y)
        for arm in arms[::-1] if i % 2 else arms:
            for event in execute(d, s, arm):
                if (event.seed, event.arm) != (s, arm):
                    raise ValueError("wrong trial")
                if len(events) >= MAX_EVENTS:
                    raise ValueError("event limit")
                events.append(event)
    trace = Trace(design=d, events=tuple(events))
    _groups(trace)
    return trace


def sign_test(signs: list[int]) -> Row:
    """Exact binomial sign test, excluding ties. One-sided alternative favors X."""
    if len(signs) > MAX_SEEDS or any(
        type(sign) is not int or sign not in (-1, 0, 1) for sign in signs
    ):
        raise ValueError("invalid sign sample")
    wins, losses = signs.count(1), signs.count(-1)
    n = wins + losses
    tail = sum(math.comb(n, i) for i in range(min(wins, losses) + 1)) / (1 << n)
    two = min(1.0, 2 * tail)
    one = tail if wins >= losses else 1 - tail + math.comb(n, wins) / (1 << n)
    return dict(
        wins=wins,
        losses=losses,
        ties=len(signs) - n,
        one_sided=one,
        two_sided=two,
        verdict="inconclusive" if two > 0.05 else "X" if wins > losses else "Y",
    )


def _trial(rows: list[Event], d: Design, target: float, up: bool) -> Row:
    best = None
    hit = None
    incumbent = Fraction(d.baseline)
    area = dict.fromkeys(CURVES, Fraction())
    last = dict.fromkeys(CURVES, Fraction())
    for e in rows:
        if not e.verified:
            continue
        score = e.verified_score
        assert score is not None
        if hit is None and (score >= target if up else score <= target):
            hit = e
        for k in CURVES:
            pos = Fraction(getattr(e, k)) / Fraction(getattr(d, "max_" + k))
            area[k] += (pos - last[k]) * incumbent
            last[k] = pos
        incumbent = (max if up else min)(incumbent, Fraction(score))
        best = score if best is None else (max if up else min)(score, best)
    for k in CURVES:
        area[k] += (1 - last[k]) * incumbent
    end = rows[-1]
    observed = {k: getattr(end, k) for k in AXES}
    failure = None if hit else end.failure
    if not hit and not failure:
        failure = (
            "budget_exhausted"
            if any(observed[k] == getattr(d, "max_" + k) for k in AXES)
            else "verifier_reject"
            if end.witness_calls and not end.verified
            else None
        )
    return dict(
        infra_error=any(e.failure == "infra_error" for e in rows),
        censored=hit is None,
        to_target=None if not hit else {k: getattr(hit, k) for k in AXES},
        observed=observed,
        best=best,
        aupc=area,
        failure=failure or ("stopped" if not hit else None),
    )


def summarize(trace: Trace, target_score: float, direction: MetricDirection) -> Row:
    if type(target_score) not in (int, float):
        raise ValueError("invalid target")
    try:
        target_score = float(target_score)
    except OverflowError as exc:
        raise ValueError("invalid target") from exc
    if not math.isfinite(target_score) or target_score < 0:
        raise ValueError("invalid target")
    direction = MetricDirection(direction)
    up = direction == MetricDirection.MAXIMIZE
    groups = _groups(trace)
    d = trace.design
    if d.baseline > target_score if up else d.baseline < target_score:
        raise ValueError("baseline incompatible with target")
    signs: dict[str, list[int]] = {k: [] for k in (*AXES, *("aupc_" + k for k in CURVES))}
    pairs: list[Row] = []
    for s in d.seeds:
        x, y = (_trial(groups[s, a], d, float(target_score), up) for a in (d.arm_x, d.arm_y))
        quarantine = x["infra_error"] or y["infra_error"]
        ratios: Row = {}
        for k in AXES:
            a, b = ((t["to_target"] or t["observed"])[k] for t in (x, y))
            if x["censored"] or y["censored"]:
                sign = int(y["censored"]) - int(x["censored"])
                kind = {1: "lower", -1: "upper", 0: "unknown"}[sign]
            else:
                sign = int(b > a) - int(a > b)
                kind = "exact"
            # Equal spend cannot establish a strict win on a plateau.
            if not quarantine and (kind == "exact" or sign * (b - a) > 0):
                signs[k].append(sign)
            try:
                ratio = b / a if a and kind != "unknown" else None
            except OverflowError as exc:
                raise ValueError("ratio overflow") from exc
            if ratio is not None and not math.isfinite(ratio):
                raise ValueError("ratio overflow")
            ratios[k] = {kind: ratio} if ratio is not None else None
        for k in CURVES:
            delta = x["aupc"][k] - y["aupc"][k]
            if not quarantine:
                signs["aupc_" + k].append((int(delta > 0) - int(delta < 0)) * (1 if up else -1))
            for arm in (x, y):
                arm["aupc"][k] = float(arm["aupc"][k])
        pairs.append(dict(seed=s, x=x, y=y, y_over_x=ratios, infra_quarantined=quarantine))
    payload: Row = dict(
        trace=trace.model_dump(mode="json"),
        target_score=float(target_score),
        direction=direction.value,
        pairs=pairs,
        tests={k: dict(sign_test(v), indeterminate=len(pairs) - len(v)) for k, v in signs.items()},
    )
    return dict(payload, receipt_digest=digest(payload))


def _unique(items: list[tuple[str, Any]]) -> Row:
    if len(dict(items)) != len(items):
        raise ValueError("duplicate key")
    return dict(items)


@contextlib.contextmanager
def _directory(path: Path, *, create: bool = False) -> Generator[int]:
    if ".." in path.parts:
        raise ValueError("parent traversal")
    flags = os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY
    fd = os.open(path.anchor or ".", flags)
    try:
        for part in path.parts[bool(path.anchor) :]:
            if create:
                with contextlib.suppress(FileExistsError):
                    os.mkdir(part, 0o700, dir_fd=fd)
            child = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = child
        yield fd
    finally:
        os.close(fd)


def _reject_constant(value: str) -> Never:
    raise ValueError("invalid JSON constant")


def load(path: Path) -> Trace:
    """Accept only bounded regular receipts through pinned directories."""
    with _directory(path.parent) as fd:
        leaf = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
        try:
            with _bounded.sized_stream(leaf, "rb", MAX_BYTES) as (stream, size):
                raw = stream.read(MAX_BYTES + 1)
        except ValueError as exc:
            raise ValueError("invalid receipt file") from exc
    if len(raw) != size or len(raw) > MAX_BYTES:
        raise ValueError("receipt too large")
    try:
        return _validate(
            json.loads(
                raw,
                object_pairs_hook=_unique,
                parse_float=_bounded.finite,
                parse_constant=_reject_constant,
            )
        )
    except (RecursionError, OverflowError) as exc:
        raise ValueError("invalid receipt") from exc


def _validate(data: Row) -> Trace:
    if (
        type(data) is not dict
        or not {"trace", "target_score", "direction", "receipt_digest"} <= data.keys()
    ):
        raise ValueError("expected receipt")
    trace = Trace.model_validate_json(canonical(data["trace"]))
    if canonical(data) != canonical(
        summarize(trace, data["target_score"], MetricDirection(data["direction"]))
    ):
        raise ValueError("receipt mismatch")
    return trace


def emit(out: Path, receipt: Row) -> None:
    """Create only, no overwrite. Walk every directory relative to a pinned fd."""
    _validate(receipt)
    text = canonical(receipt)
    if len(text.encode()) + 1 > MAX_BYTES:
        raise ValueError("receipt too large")
    lines = [
        "# Controlled A/B",
        "",
        f"Receipt: {digest({k: v for k, v in receipt.items() if k != 'receipt_digest'})}",
        "",
        "X wins / losses / ties / indeterminate (two-sided sign test)",
    ]
    for k in (*AXES, *("aupc_" + k for k in CURVES)):
        t = receipt["tests"][k]
        lines.append(
            f"- {k}: {int(t['wins'])} / {int(t['losses'])} / {int(t['ties'])} / {int(t['indeterminate'])}; p={float(t['two_sided']):.6g}"
        )
    with _directory(out, create=True) as fd:
        published: list[str] = []
        try:
            for name, body in [("summary.md", "\n".join(lines)), ("experiment_receipt.json", text)]:
                temp = ".tmp-" + secrets.token_hex(16)
                leaf = os.open(
                    temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=fd
                )
                try:
                    with _bounded.regular(leaf, "w", encoding="utf8") as stream:
                        stream.write(body + "\n")
                        stream.flush()
                        os.fsync(leaf)
                    os.link(temp, name, src_dir_fd=fd, dst_dir_fd=fd, follow_symlinks=False)
                    published.append(name)
                finally:
                    os.unlink(temp, dir_fd=fd)
                os.fsync(fd)
        except BaseException:
            for name in reversed(published):
                os.unlink(name, dir_fd=fd)
            os.fsync(fd)
            raise
