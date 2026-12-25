"""Bind two freshly computed offline plans. No execution or approval.

There is no pilot or card writer. See multiblock_planner and hypothesis_ab_compiler
for their raw formats. The planner hashes normalized input, the compiler raw bytes.
Only the card is reopened: unsuccessful compilations omit even valid trial fields.
Publish into a trusted existing parent on Linux.
"""

import errno
import hashlib
import json
import os
import re
import secrets
import stat
from collections.abc import Generator
from contextlib import contextmanager
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import Any, NamedTuple

from swarmlab.contracts.atomic import atomic_place_new
from swarmlab.contracts.harness_policy import loads_strict_json
from swarmlab.contracts.secret_guard import detect_in_object
from swarmlab.rsi import hypothesis_ab_compiler as compiler
from swarmlab.rsi import multiblock_planner as planner
from swarmlab.rsi.controlled_ab import canonical, digest

type Row = dict[str, Any]
NOTICE = (
    "Offline only. BOUND means the plans match under the caller's declared arm mapping. "
    "It does not approve the study or guarantee an effect. COMPILED alone is not approval. "
    "The files cannot verify the label-to-setting mapping. Nothing is executed."
)

REFUSAL_NOTICE = (
    " No schedule exists. Only refusal checks ran against the card. "
    "A binding would require the same packs; no pack match is established. "
    "Null shortfalls and counts do not indicate a pass."
)

# Descriptor walk and bounded read adapted from hypothesis_ab_compiler._parent and
# _read: keep all ancestors pinned rather than checking symlinks before opening.
DIR = compiler.DIR
LIMIT = compiler.LIMIT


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


class _Trials(NamedTuple):
    cap: Fraction
    targets: list[str]
    refusal_caps: dict[str, list[int]]


def _verified_trials(path: Path, compiled: Row, failures: set[str]) -> _Trials | None:
    expected = compiled["inputs_sha256"].get("card")
    if not expected or "invalid_card" in compiled["findings"]:
        return None
    try:
        raw = _read(path)
    except OSError as exc:
        if exc.errno not in (errno.ENOENT, errno.ENOTDIR, errno.ELOOP, errno.ENXIO, errno.EISDIR):
            raise
        failures.add("input_changed")
        return None
    except ValueError:
        failures.add("input_changed")
        return None
    if hashlib.sha256(raw).hexdigest() != expected:
        failures.add("input_changed")
        return None
    # The compiler already checked these exact bytes for decimal round trips,
    # depth and field counts. Do not use a malformed trial declaration.
    text = raw.decode("utf8")
    card = compiler.HypothesisCard.model_validate(loads_strict_json(text))
    try:
        allocations = card.allocations()
    except ValueError as exc:
        if str(exc) not in ("unmatchable_cap", "lossy_design_cap"):
            return None
        allocations = []
    refusal_caps: dict[str, list[int]] = {}
    if compiled["verdict"] == "INCOMPLETE" and allocations:
        # allocations() is problem-major in card order, not planner sort order.
        width = len(card.seeds)
        for i, name in enumerate(card.target_problems):
            refusal_caps[name] = allocations[i * width : (i + 1) * width]
    cap = Fraction(json.loads(text, parse_float=Decimal)["budget_cap_usd"])
    units = cap * compiler.UNIT
    if units.denominator != 1:
        failures.add("fractional_micro_usd")
    elif units % 2:
        failures.add("odd_micro_usd")
    if units < 2 * card.episodes_per_arm:
        failures.add("cap_too_small")
    return _Trials(cap, card.target_problems, refusal_caps)


def _affordability(
    source: Row, hill: Row, caps: list[int], failures: set[str], *, projected: bool
) -> Row:
    # An unfinished run's confirmed spend is a lower bound. It can prove a
    # shortfall, but only a complete planner projection can establish zero.
    maxima: dict[str, Fraction] = {}
    if source["spend_basis"] in planner.ROUTER_BASES:
        for block in hill["pilot"]:
            for run in block["runs"]:
                if run["spend_usd"] not in (None, "free"):
                    cost = Fraction(run["spend_usd"])
                    if cost > planner.UNUSABLE_USD:
                        arm = run["arm"]
                        maxima[arm] = max(maxima.get(arm, Fraction()), cost)
    smallest = Fraction(min(caps), compiler.UNIT)
    result: Row = {}
    for arm in source["arms"]:
        if arm not in maxima:
            result[arm] = None
            continue
        gap = max(Fraction(), maxima[arm] - smallest)
        if gap:
            failures.add("arm_cap_shortfall")
        result[arm] = dict(
            max_usd=str(maxima[arm]), shortfall_usd=str(gap) if gap or projected else None
        )
    return result


def _compare(
    planned: Row,
    compiled: Row,
    mapping: Row,
    trials: _Trials | None,
    failures: set[str],
) -> list[Row]:
    source = planned["input"]
    if source is None:
        return []
    pair = len(source["arms"]) == 2 and len(source["comparisons"]) == 1
    if not pair:
        failures.add("unsupported_multi_arm")
    if len(source["comparisons"]) == 1 and source["comparisons"][0] != mapping:
        failures.add("arm_label_mismatch")
    cap = source["budget_cap_usd"]
    if cap is None:
        failures.add("missing_pilot_cap")
    elif trials and Fraction(cap) != trials.cap:
        failures.add("budget_cap_mismatch")
    hills = {h["problem_pack"]["problem"]: h for h in source["hills"]}
    if not compiled["blocks"] and trials and set(trials.targets) != hills.keys():
        failures.add("problem_set_mismatch")
    by_problem: dict[str, list[int]] = {}
    mismatched: set[str] = set()
    for block in compiled["blocks"]:
        pack = block["design"]["problem_pack"]
        name = pack["problem"]
        by_problem.setdefault(name, []).append(block["micro_usd_per_arm"])
        if name in hills and hills[name]["problem_pack"] != pack:
            mismatched.add(name)
            failures.add("problem_pack_mismatch")
    if compiled["blocks"] and by_problem.keys() != hills.keys():
        failures.add("problem_set_mismatch")
    # Any binding must use the pilot pack for this name. A different pack
    # would itself preclude binding, never repair a count or cost conflict.
    scheduled = bool(compiled["blocks"])
    limits = by_problem if scheduled or not trials else trials.refusal_caps
    reports: list[Row] = []
    for row in planned["hills"]:
        name = row["problem"]
        caps = limits.get(name, [])
        counts = len(caps) if limits else None
        if counts is not None and row["blocks"] is not None and counts != row["blocks"]:
            failures.add("block_count_mismatch")
        costs = None
        if caps and pair and name not in mismatched:
            costs = _affordability(
                source,
                hills[name],
                caps,
                failures,
                projected=scheduled and row["spend_usd"] is not None,
            )
        reports.append(
            dict(
                problem=name,
                planned_blocks=row["blocks"],
                scheduled_blocks=counts if scheduled else None,
                affordability=costs,
                pilot_costs_projected=row["spend_usd"] is not None,
                promise=row["promise"],
                warnings=row["warnings"],
                findings=["planner:" + code for code in row["findings"]],
            )
        )
    return reports


def compile_plan(
    pilot: Path,
    *,
    card: Path,
    control_label: str,
    treatment_label: str,
    catalog: Path | None = None,
    catalog_sha256: str | None = None,
    audit: Path | None = None,
) -> Row:
    mapping = dict(control=control_label, treatment=treatment_label)
    if any(
        len(v) > 160 or not re.fullmatch(planner.LABEL, v) for v in mapping.values()
    ) or detect_in_object(mapping):
        raise ValueError("invalid label")
    planned = planner.compile_plan(pilot)
    compiled = compiler.compile_plan(
        card, catalog=catalog, catalog_sha256=catalog_sha256, audit=audit
    )
    failures: set[str] = set()
    trials = _verified_trials(card, compiled, failures)
    hills = _compare(planned, compiled, mapping, trials, failures)
    statuses = planned["verdict"], compiled["verdict"]
    if failures or "REFUSED" in statuses:
        verdict = "REFUSED"
    elif statuses == ("READY", "COMPILED"):
        verdict = "BOUND"
    else:
        verdict = "INCOMPLETE"
    findings = failures.union(
        ("planner:" + c for c in planned["findings"]),
        ("compiler:" + c for c in compiled["findings"]),
        (c for h in hills for c in h["findings"]),
    )
    checks = "not_evaluated"
    notice = NOTICE
    if hills and trials and trials.refusal_caps:
        checks = "no_schedule_refusal_only"
        notice += REFUSAL_NOTICE
    elif compiled["blocks"] and hills:
        checks = (
            "evaluated"
            if all(h["pilot_costs_projected"] and h["affordability"] for h in hills)
            else "partial"
        )
    body: Row = dict(
        schema="planner-compiler-binding/v1",
        notice=notice,
        verdict=verdict,
        findings=sorted(findings),
        caller_declared_mapping=mapping,
        planner={
            k: planned[k] for k in ("verdict", "input_sha256", "plan_sha256", "design", "notes")
        },
        compiler={k: compiled[k] for k in ("verdict", "inputs_sha256", "plan_sha256")},
        card_cap_usd=str(trials.cap) if trials else None,
        hills=hills,
        schedule_checks=checks,
        blocks=[
            dict(
                block=b["block"],
                problem=b["design"]["problem_pack"]["problem"],
                micro_usd_per_arm=b["micro_usd_per_arm"],
            )
            for b in compiled["blocks"]
        ],
    )
    return dict(body, plan_sha256=digest(body))


def render(result: Row) -> str:
    lines = [
        f"# Two-arm binding: {result['verdict']}",
        "",
        result["notice"],
        "",
        f"Caller declaration: `{canonical(result['caller_declared_mapping'])}`",
        f"Planner: {result['planner']['verdict']}. Compiler: {result['compiler']['verdict']}.",
        f"Card cap, USD: {result['card_cap_usd'] or 'unavailable'}",
        f"Analysis: `{canonical(result['planner']['design'])}`",
        "See `planner.notes` in `binding.json` for assumptions and limits of the promises.",
        "With incomplete costs, reported shortfalls are lower bounds, not final amounts.",
        f"Block count and affordability: {result['schedule_checks']}. Null means unavailable.",
        *(f"- `{code}`" for code in result["findings"]),
    ]
    for hill in result["hills"]:
        lines += [
            "",
            f"## `{hill['problem']}`",
            f"- Promise: {hill['promise'] or 'none'}",
            f"- Blocks planned / scheduled: {hill['planned_blocks']} / {hill['scheduled_blocks']}",
            f"- Pilot maxima and shortfalls at the smallest cap: `{canonical(hill['affordability'])}`",
            *(f"- Warning: `{w}`" for w in hill["warnings"]),
        ]
    lines += [
        "",
        *(f"{key} SHA-256: `{result[key]['plan_sha256']}`" for key in ("planner", "compiler")),
        f"Binding SHA-256: `{result['plan_sha256']}`",
    ]
    return "\n".join(lines)


# Publication protocol adapted from multiblock_planner.publish (fixed report names).
def publish(output: Path, result: Row) -> None:
    """Place both reports at once. Leave private staging on failure, never unlink by name."""
    reports = (("PLAN.md", render(result)), ("binding.json", canonical(result)))
    with _parent(output) as parent:
        try:
            os.stat(output.name, dir_fd=parent, follow_symlinks=False)
        except FileNotFoundError:
            pass
        else:
            raise FileExistsError
        stage = ".binding-" + secrets.token_hex(16)
        os.mkdir(stage, 0o700, dir_fd=parent)
        folder = os.open(stage, DIR, dir_fd=parent)
        try:
            for name, body in reports:
                flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW | os.O_NONBLOCK
                with os.fdopen(os.open(name, flags, 0o600, dir_fd=folder), "wb") as dest:
                    dest.write((body + "\n").encode())
                    dest.flush()
                    os.fsync(dest.fileno())
            os.fsync(folder)
            root = Path(f"/proc/self/fd/{parent}")
            atomic_place_new(root / stage, root / output.name)
            os.fsync(parent)
        finally:
            os.close(folder)
