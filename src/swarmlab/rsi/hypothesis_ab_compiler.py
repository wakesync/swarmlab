"""Offline Track 2 planning only. No live spend.

There is no existing card, catalog or plan writer. Supply a HypothesisCard object
and a list of CatalogEntry objects (see fields below), pinning the raw catalog
bytes by SHA-256. Each arm repeats the four common trial fields and specifies
model_tier, tool_set, max_turns and one or more coordination settings. Settings
are opaque labels (turn0_brief may also be text). The optional audit is the
SRPS v0.1 list, not a signed publication; GRADE_C_SLOP maps to reject. Without
coverage we cannot compile. Inputs and outputs are unsigned: we cannot detect
false declarations, hidden confounders, forged audits or mislabeled splits.

The global USD cap covers both arms. One episode per arm per problem and seed.
Each block embeds a one-seed controlled_ab.Design, so run() actually follows
the scheduled order even across pack or price changes. A is always control,
not always X. Arm settings require a caller-supplied executor; primary metric,
direction and expected effect are preregistration, not Design fields. No score
target for summarize() is inferred. coord_diagnostics needs three completed
fleet arms, not this plan. The plan digest uses controlled_ab.canonical on all
fields except plan_sha256. Publish only into a trusted existing parent on Linux.
"""

import errno
import hashlib
import json
import math
import os
import re
import secrets
import stat
from collections.abc import Generator
from contextlib import contextmanager
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path
from typing import Annotated, Any, Literal, cast

from pydantic import BeforeValidator, Field, TypeAdapter

from swarmlab.contracts.atomic import atomic_place_new
from swarmlab.contracts.harness_policy import loads_strict_json
from swarmlab.contracts.secret_guard import detect_in_object
from swarmlab.rsi import _bounded
from swarmlab.rsi.controlled_ab import BoundedInt, Design, Frozen, Pack, canonical, digest

type Row = dict[str, Any]
LIMIT = 4 * 1024 * 1024
MAX_BLOCKS = 4096
UNIT = 1_000_000
DIR = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_NONBLOCK
NOTICE = (
    "Offline planning only; never triggers live spend. Supply a card, a trusted raw catalog "
    "SHA-256 and catalog, and SRPS audit coverage. Inputs and plan are unsigned. Cannot "
    "detect false splits, forged audits or hidden confounders. The executor must implement "
    "the arm settings. A is control, B treatment; X is first in each block. Metric, direction "
    "and effect are declarations. Coordination diagnostics require three completed arms. "
    "Map X and Y back to A and B using arm_x and arm_y. Single blocks are always "
    "inconclusive; combining them requires a separate analysis. Order balance is for "
    "the total, not each problem. Settings differing only in case, spacing or Unicode "
    "form count as different. A no-brief control cannot be specified for turn0_brief."
)
RULE = (
    "One episode per arm per problem and seed: episodes_per_arm equals the number of "
    "problems times the number of seeds. Each pair has one design. Change exactly one "
    "of board_mode, niche_strategy, turn0_brief or routing_policy. "
    "Global cap in whole microdollars, split equally between arms. Divide each half by "
    "the block count; first blocks in problem then seed order get one extra unit per arm "
    "until the remainder is exhausted. Odd total units are refused. Each trial needs at "
    "least one microdollar (above 1e-7 USD)."
)


def _real(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("number required")
    result = float(value)
    if (
        not math.isfinite(result)
        or result != value
        or (isinstance(value, int) and Decimal(str(result)) != value)
    ):
        raise ValueError("lossy number")
    return result


Real = Annotated[float, BeforeValidator(_real)]
Positive = Annotated[BoundedInt, Field(gt=0)]
Label = Annotated[
    str, Field(min_length=1, max_length=160, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.:/+-]*$")
]
Text = Annotated[str, Field(max_length=2048, pattern=r"^[^\s\p{C}](?:[^\p{C}]*[^\s\p{C}])?$")]
Brief = Annotated[
    str, Field(max_length=12000, pattern=r"^[^\s\p{C}](?:(?:[^\p{C}]|\n)*[^\s\p{C}])?$")
]
Variable = Literal["board_mode", "niche_strategy", "turn0_brief", "routing_policy"]


class _Mismatch(ValueError):
    """Only fixed diagnostic codes, never input values."""


class Trials(Frozen):
    target_problems: list[Label] = Field(min_length=1, max_length=256)
    episodes_per_arm: Positive = Field(le=MAX_BLOCKS)
    budget_cap_usd: Real = Field(gt=1e-7)
    seeds: list[BoundedInt] = Field(min_length=1, max_length=MAX_BLOCKS)


class Arm(Trials):
    model_tier: Label
    tool_set: list[Label] = Field(max_length=256)
    max_turns: Positive
    board_mode: Label | None = None
    niche_strategy: Label | None = None
    turn0_brief: Brief | None = None
    routing_policy: Label | None = None


class HypothesisCard(Trials):
    hypothesis_id: Label
    topic: Text
    source_ids: list[Text] = Field(min_length=1, max_length=4096)
    independent_variable: Variable
    control_arm: Arm
    treatment_arm: Arm
    primary_metric: Label
    direction: Literal["minimize", "maximize"]
    expected_min_effect: Real = Field(gt=0)

    def allocations(self) -> list[int]:
        """Validate every supplied arm field, then return per-block, per-arm caps."""
        a, b = (
            arm.model_dump(exclude_unset=True) for arm in (self.control_arm, self.treatment_arm)
        )
        if a.keys() != b.keys() or None in a.values() or None in b.values():
            raise _Mismatch("incomplete_arm_settings")
        if {key for key in a if a[key] != b[key]} != {self.independent_variable}:
            raise _Mismatch("not_one_declared_change")
        if any(a[key] != getattr(self, key) for key in Trials.model_fields):
            raise _Mismatch("arm_card_mismatch")
        for values in (
            self.target_problems,
            self.seeds,
            self.source_ids,
            self.control_arm.tool_set,
        ):
            if len(values) != len(set(values)):
                raise _Mismatch("duplicate_trial_reference")
        n = self.episodes_per_arm
        if n != len(self.target_problems) * len(self.seeds):
            raise _Mismatch("episode_count_mismatch")
        half = Fraction(str(self.budget_cap_usd)) * UNIT / 2
        if half.denominator != 1 or half < n:
            raise _Mismatch("unmatchable_cap")
        base, extra = divmod(int(half), n)
        caps = [base + int(i < extra) for i in range(n)]
        for cap in set(caps):
            _usd(cap)
        return caps


class CatalogEntry(Frozen):
    problem_pack: Pack
    split: Literal["train", "held_out", "never_train"]
    never_train: bool
    baseline: Real = Field(ge=0)
    max_tokens: Positive
    max_wall_seconds: Real = Field(gt=0)
    max_witness_calls: Positive


class Audit(Frozen):
    source_id: str
    phantom_citations_found: int = Field(ge=0)
    stat_inconsistency_flags: list[str] = Field(max_length=4096)
    ablation_present: bool
    replication_status: Literal["replicated", "failed_replication", "not_applicable", "unverified"]
    slop_verdict: Literal["pass", "warn", "reject"]


def _usd(units: int) -> float:
    value = units / UNIT
    if Fraction(str(value)) * UNIT != units or (value.is_integer() and int(value) * UNIT != units):
        raise _Mismatch("lossy_design_cap")
    return value


def _catalog(data: object) -> dict[str, CatalogEntry]:
    rows = TypeAdapter(list[CatalogEntry]).validate_python(data, strict=True)
    result: dict[str, CatalogEntry] = {}
    for row in rows:
        p = row.problem_pack
        if (
            p.problem in result
            or not p.witness.strip()
            or not p.problem.strip()
            or len(p.witness) > 256
            or not p.witness.isprintable()
        ):
            raise ValueError("bad pack")
        result[p.problem] = row
    return result


def _audits(data: object) -> dict[str, Audit]:
    rows = TypeAdapter(list[Audit]).validate_python(data, strict=True)
    result: dict[str, Audit] = {}
    for row in rows:
        flags = row.stat_inconsistency_flags
        if (
            row.source_id in result
            or not row.source_id.strip()
            or any(not s.strip() or "\x00" in s for s in (row.source_id, *flags))
            or len(set(flags)) != len(flags)
            or ((flags or row.phantom_citations_found) and row.slop_verdict != "reject")
            or (row.replication_status == "failed_replication" and row.slop_verdict == "pass")
        ):
            raise ValueError("invalid SRPS audit")
        result[row.source_id] = row
    return result


def _schedule(card: HypothesisCard, catalog: dict[str, CatalogEntry], caps: list[int]) -> list[Row]:
    blocks: list[Row] = []
    for problem in card.target_problems:
        entry = catalog[problem]
        for seed in card.seeds:
            i = len(blocks)
            order = "BA" if i % 2 else "AB"
            design = Design(
                arm_x=order[0],
                arm_y=order[1],
                seeds=(seed,),
                max_cost_usd=_usd(caps[i]),
                problem_pack=entry.problem_pack,
                pack_lock_sha256=digest(entry.problem_pack.model_dump()),
                baseline=entry.baseline,
                max_tokens=entry.max_tokens,
                max_wall_seconds=entry.max_wall_seconds,
                max_witness_calls=entry.max_witness_calls,
            )
            design.check()
            blocks.append(
                dict(
                    block=i + 1,
                    order=order,
                    micro_usd_per_arm=caps[i],
                    design=design.model_dump(mode="json"),
                )
            )
    return blocks


def _decimal(token: str) -> float:
    value = float(token)
    if (
        not math.isfinite(value)
        or Decimal(token) != Decimal(str(value))
        or (value.is_integer() and Decimal(token) != int(value))
    ):
        raise ValueError("changed decimal")
    return value


def _bound(value: object, depth: int) -> None:
    if depth > 8:
        raise ValueError("nesting limit")
    if isinstance(value, list):
        items = cast(list[object], value)
        if len(items) > 16384:
            raise ValueError("row limit")
        for item in items:
            _bound(item, depth + 1)
    elif isinstance(value, dict):
        fields = cast(Row, value)
        if len(fields) > 32:
            raise ValueError("field limit")
        for item in fields.values():
            _bound(item, depth + 1)


def _decode(raw: bytes) -> object:
    text = raw.decode("utf8")
    value = loads_strict_json(text)
    # Check original numeric lexemes too: the standard decoder rounds and overflows.
    json.loads(text, parse_float=_decimal)
    json.dumps(value, ensure_ascii=False, allow_nan=False).encode()
    _bound(value, 0)
    return value


@contextmanager
def _parent(path: Path) -> Generator[int]:
    if not path.name or ".." in path.parts:
        raise ValueError("unsafe path")
    fd = os.open(path.anchor or ".", DIR)
    try:
        for part in path.parts[bool(path.anchor) : -1]:
            child = os.open(part, DIR, dir_fd=fd)
            os.close(fd)
            fd = child
        yield fd
    finally:
        os.close(fd)


def _read(path: Path) -> bytes:
    with _parent(path) as parent:
        fd = os.open(
            path.name, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW | os.O_NOCTTY, dir_fd=parent
        )
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_size > LIMIT:
                raise ValueError("unsafe input")
            with os.fdopen(fd, "rb", closefd=False) as stream:
                raw = stream.read(LIMIT + 1)
            if len(raw) != info.st_size or os.fstat(fd).st_ctime_ns != info.st_ctime_ns:
                raise ValueError("unstable input")
            return raw
        finally:
            os.close(fd)


def _usd_text(units: int) -> str:
    whole, fraction = divmod(units, UNIT)
    return f"{whole}.{fraction:06d}"


def compile_plan(
    card: Path,
    *,
    catalog: Path | None = None,
    catalog_sha256: str | None = None,
    audit: Path | None = None,
) -> Row:
    """Missing evidence is incomplete unless any available input proves refusal."""
    hashes: dict[str, str] = {}
    missing: list[str] = []
    refused: list[str] = []
    data: dict[str, object] = {}
    for key, path in (("card", card), ("catalog", catalog), ("audit", audit)):
        if path is None:
            missing.append("missing_" + key)
            continue
        try:
            raw = _read(path)
            hashes[key] = hashlib.sha256(raw).hexdigest()
            data[key] = _decode(raw)
        except FileNotFoundError:
            missing.append("missing_" + key)
        except OSError as exc:
            if exc.errno not in (errno.ENOTDIR, errno.ELOOP, errno.ENXIO, errno.EISDIR):
                raise
            refused.append("unsafe_" + key)
        except (ValueError, RecursionError, OverflowError, InvalidOperation):
            refused.append("invalid_" + key)
    if catalog_sha256 is None:
        missing.append("missing_catalog_pin")
    elif not re.fullmatch("[a-f0-9]{64}", catalog_sha256) or (
        "catalog" in hashes and hashes["catalog"] != catalog_sha256
    ):
        refused.append("invalid_catalog_pin")
    packs: dict[str, CatalogEntry] = {}
    audits: dict[str, Audit] = {}
    hypothesis = None
    caps: list[int] = []
    for key, value in data.items():
        try:
            if key == "catalog":
                packs = _catalog(value)
            elif key == "audit":
                audits = _audits(value)
            else:
                hypothesis = HypothesisCard.model_validate(value)
                caps = hypothesis.allocations()
                if detect_in_object(value):
                    refused.append("credential_detected")
        except _Mismatch as exc:
            refused.append(str(exc))
        except (ValueError, OverflowError):
            refused.append("invalid_" + key)
    if hypothesis is not None:
        for source in hypothesis.source_ids:
            if source not in audits:
                missing.append("unaudited_source")
            elif audits[source].slop_verdict == "reject":
                refused.append("rejected_source")
        excluded = {
            row.problem_pack.content_sha256
            for row in packs.values()
            if row.split != "train" or row.never_train
        }
        targets = [
            packs[p].problem_pack.content_sha256 for p in hypothesis.target_problems if p in packs
        ]
        if excluded & set(targets):
            refused.append("excluded_content")
        if len(set(targets)) != len(targets):
            refused.append("duplicate_content")
        for problem in hypothesis.target_problems:
            if problem not in packs:
                missing.append("unknown_problem")
            elif packs[problem].split != "train" or packs[problem].never_train:
                refused.append("excluded_problem")
            elif detect_in_object(packs[problem].problem_pack.model_dump()):
                refused.append("credential_detected")
    plan: Row = dict(
        schema="hypothesis-ab-v1",
        notice=NOTICE,
        allocation_rule=RULE,
        inputs_sha256=hashes,
        findings=sorted(set(refused + missing)),
        blocks=[],
    )
    if not refused and not missing and hypothesis is not None:
        blocks = _schedule(hypothesis, packs, caps)
        proposal = hypothesis.model_dump(exclude_unset=True)
        plan.update(
            total_cap_usd=_usd_text(2 * sum(caps)),
            cap_per_arm_usd=_usd_text(sum(caps)),
            card=proposal,
            blocks=blocks,
            order_balance="one extra AB" if len(blocks) % 2 else "balanced",
        )
    plan["verdict"] = "REFUSED" if refused else "INCOMPLETE" if missing else "COMPILED"
    return dict(plan, plan_sha256=digest(plan))


def publish(output: Path, plan: Row) -> None:
    """Place both reports at once. Leave private staging on failure, never unlink by name."""
    lines = [
        f"# Hypothesis A/B: {plan['verdict']}",
        "",
        f"Total cap (both arms), USD: {plan.get('total_cap_usd', 'not scheduled')}",
        "",
        f"Cap per arm, USD: {plan.get('cap_per_arm_usd', 'not scheduled')}",
        "",
        NOTICE,
        "",
        RULE,
        "",
        f"Plan SHA-256: `{plan['plan_sha256']}`",
        "",
        f"Paired blocks: {len(plan['blocks'])}. Order: {plan.get('order_balance', 'not scheduled')}.",
        *(f"- `{code}`" for code in plan["findings"]),
    ]
    reports = (("PLAN.md", "\n".join(lines)), ("ab_plan.json", canonical(plan)))
    with _parent(output) as parent:
        try:
            os.stat(output.name, dir_fd=parent, follow_symlinks=False)
        except FileNotFoundError:
            pass
        else:
            raise FileExistsError
        stage = ".ab-" + secrets.token_hex(16)
        os.mkdir(stage, 0o700, dir_fd=parent)
        folder = os.open(stage, DIR, dir_fd=parent)
        try:
            for name, body in reports:
                flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW | os.O_NONBLOCK
                with _bounded.regular(os.open(name, flags, 0o600, dir_fd=folder), "wb") as dest:
                    dest.write((body + "\n").encode())
                    dest.flush()
                    os.fsync(dest.fileno())
            os.fsync(folder)
            root = Path(f"/proc/self/fd/{parent}")
            atomic_place_new(root / stage, root / output.name)
            os.fsync(parent)
        finally:
            os.close(folder)
