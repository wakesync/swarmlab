"""Offline advice for one WorkTicket JSON document (one ticket or up to 60).

TicketSwarmCoordinator does not read a plan. It claims via ticket_store.candidates,
requires MERGED dependencies, rebases to current main and runs at most max_agents.
Admission still needs each ticket's own base check. TicketStore._affords counts
USD across generations, so reserve budget.usd once, not once per attempt.

Optional listings use parse_open_pr_files shapes (JSON array, object of arrays,
or one path per line; use [] for none). No special active-lane or frozen-list
writer is assumed. Frozen patterns are repository-rooted, case-insensitive
component prefixes with an optional trailing slash. '*' and '?' match within a
component; a whole '**' component matches zero or more components. No classes,
escapes or '..'. Owning an ancestor of a possible match also conflicts,
except when only '**' or a wildcard without a dot matched the final component
and it looks like a file with an extension starting with a letter. This can
miss a directory named like a file (foo.d); freeze such directories explicitly.
Dotfiles, extensionless names and numeric suffixes remain possible directories.
"""

import contextlib
import json
import os
import re
import secrets
from dataclasses import asdict, dataclass
from decimal import Context, Decimal, localcontext
from fnmatch import fnmatchcase
from itertools import combinations
from pathlib import Path
from typing import Never, cast

from swarmlab.cluster._ticket_bounded import best_effort_fsync_dir, check_json_depth, is_str
from swarmlab.cluster.ticket_store import overlap
from swarmlab.cluster.ticket_swarm import MAX_AGENTS
from swarmlab.contracts.work_ticket import (
    TicketLintReport,
    WorkTicket,
    decode_ticket,
    is_repository_path,
    lint_tickets,
    parse_ticket_text,
)
from swarmlab.telemetry.limits import directory_fd, read_artifact
from swarmlab.telemetry.scrubber import find_leaks

MAX_INPUT_BYTES = 1 << 20
MAX_OUTPUT_BYTES = 4 << 20
MAX_JSON_DEPTH = 64
MAX_INT_DIGITS = 18
MAX_FLOAT_TOKEN_LEN = 64
MAX_LISTING_ENTRIES = 2048
MAX_LISTING_LINES = 8192
MAX_LISTING_LINE_BYTES = 4096
MAX_FROZEN_PATTERNS = 128
MAX_PATTERN_CHARS = 512
MAX_PATTERN_COMPONENTS = 32
MAX_TICKETS = 60
MAX_EXPANSION_BYTES = 64 << 20
MAX_WAVE_ITERATIONS = MAX_TICKETS
_O_CLOEXEC = getattr(os, "O_CLOEXEC", 0)

_NOTICE = (
    "Advice only, not admission. Each ticket still needs its own base check. "
    "TicketSwarmCoordinator does not read this plan: it claims via ticket_store.candidates, "
    "requires MERGED dependencies, rebases to current main and runs at most max_agents. "
    f"The coordinator caps wave size at MAX_AGENTS ({MAX_AGENTS}). "
    "USD amounts are reserves for whole tickets across attempts, not a ceiling on spend."
)


class Refusal(ValueError):
    """Static diagnostics or contract lint codes only, safe for the terminal."""


def _read(path: Path) -> str:
    if ".." in path.parts:
        raise Refusal("input paths cannot contain parent traversal")
    root = Path(path.anchor or ".")
    return read_artifact(root, path.relative_to(root), MAX_INPUT_BYTES).decode("utf-8")


def _pairs(items: list[tuple[str, object]]) -> dict[str, object]:
    data = dict(items)
    if len(data) != len(items):
        raise Refusal("duplicate JSON key")
    return data


def _integer(raw: str) -> int:
    if len(raw) > MAX_INT_DIGITS:
        raise Refusal("oversized integer")
    return int(raw)


def _constant(raw: str) -> Never:
    raise Refusal("nonfinite JSON constant")


def _number(raw: str) -> float:
    # parse_ticket_text and decode_ticket use floats. Never silently round a
    # submitted decimal into a cheaper ticket (or underflow one to zero).
    if (
        len(raw) > MAX_FLOAT_TOKEN_LEN
        or not -MAX_INT_DIGITS <= Decimal(raw).adjusted() <= MAX_INT_DIGITS
    ):
        raise Refusal("number outside supported range")
    value = float(raw)
    if Decimal(str(value)) != Decimal(raw):
        raise Refusal("lossy ticket number")
    return value


def _strict(text: str) -> object:
    try:
        parsed = json.loads(
            text,
            object_pairs_hook=_pairs,
            parse_int=_integer,
            parse_constant=_constant,
            parse_float=_number,
        )
        check_json_depth(parsed, MAX_JSON_DEPTH)
        return parsed
    except (ValueError, ArithmeticError, RecursionError) as exc:
        raise Refusal("invalid or out-of-range JSON") from exc


def _listing(path: Path | None) -> tuple[str, ...]:
    if path is None:
        return ()
    raw_text = _read(path)
    text = raw_text.strip()
    if not text:
        raise Refusal("empty listing; use [] for none")
    if text[0] not in "[{" and path.suffix.lower() != ".json":
        physical_lines = raw_text.splitlines(keepends=True)
        if len(physical_lines) > MAX_LISTING_LINES:
            raise Refusal("invalid listing")
        items: list[str] = []
        for raw_line in physical_lines:
            if len(raw_line.encode("utf-8")) > MAX_LISTING_LINE_BYTES:
                raise Refusal("invalid listing")
            cleaned = raw_line.strip()
            if cleaned:
                items.append(cleaned)
    else:
        data = _strict(text)
        groups = cast(dict[str, object], data).values() if isinstance(data, dict) else [data]
        items = []
        for group in groups:
            if not isinstance(group, list):
                raise Refusal("expected path lists")
            for item in cast(list[object], group):
                if not isinstance(item, str):
                    raise Refusal("expected path strings")
                items.append(item.strip())
    if len(items) > MAX_LISTING_ENTRIES or any(not item for item in items):
        raise Refusal("invalid listing")
    return tuple(items)


def _pattern(raw: str) -> tuple[str, ...]:
    path = raw.removesuffix("/").casefold()
    parts = tuple(path.split("/"))
    if (
        not raw.isascii()
        or ".." in path
        or len(path) > MAX_PATTERN_CHARS
        or len(parts) > MAX_PATTERN_COMPONENTS
        or not is_repository_path(path.replace("*", "x").replace("?", "x"))
        or any("**" in part and part != "**" for part in parts)
    ):
        raise Refusal("invalid frozen pattern")
    return parts


def _matches(pattern: tuple[str, ...], owned: str) -> bool:
    # Track possible next pattern positions. Either side reaching the end
    # while the other still matches is a directory/file conflict.
    positions = {0}
    components = owned.casefold().split("/")
    matched_dotted = False
    for component in components:
        matched_dotted = False
        following: set[int] = set()
        for index in range(len(pattern)):
            if index not in positions:
                continue
            if pattern[index] == "**":
                positions.add(index + 1)
                following.add(index)
            elif fnmatchcase(component, pattern[index]):
                matched_dotted = matched_dotted or "." in pattern[index]
                following.add(index + 1)
        if len(pattern) in positions:
            return True
        if not following:
            return False
        positions = following
    # A full match, or a pattern component that itself has a dot, still conflicts.
    complete = any(set(pattern[index:]) <= {"**"} for index in positions)
    return complete or matched_dotted or not re.fullmatch(r"[^.].*\.[a-z][a-z0-9]*", components[-1])


def _tickets(path: Path) -> list[WorkTicket]:
    if path.suffix.lower() in (".yaml", ".yml"):
        raise Refusal("tickets must be JSON only; convert YAML before planning")
    text = _read(path)
    _strict(text)
    try:
        payloads = parse_ticket_text(text, "tickets")
    except ValueError:
        raise Refusal("invalid ticket document") from None
    if len(payloads) > MAX_TICKETS:
        raise Refusal("too many tickets")
    tickets: list[WorkTicket] = []
    for index, (_, payload) in enumerate(payloads):
        position = f"at position {index} (zero-based)"
        try:
            ticket = decode_ticket(payload)
        except ValueError:
            raise Refusal(f"invalid ticket schema {position}") from None
        # Bound the contract linter's pairwise work before invoking it.
        for field, count, maximum in (
            ("owned_files", len(ticket.owned_files), 32),
            ("read_first", len(ticket.read_first), 64),
            ("depends_on", len(ticket.depends_on), 60),
            ("check", len(ticket.check), 128),
            ("proof.command", len(ticket.proof.command), 128),
            ("proof.mutations", len(ticket.proof.mutations), 64),
        ):
            if count > maximum:
                raise Refusal(f"{field} exceeds {maximum} entries {position}")
        if find_leaks(ticket.id):
            raise Refusal(f"ticket ID looks like a secret {position}")
        budget = cast(dict[str, object], payload)["budget"]
        raw = cast(dict[str, object], budget)["usd"]
        if Decimal(str(raw)) != Decimal(str(ticket.budget.usd)):
            raise Refusal(f"lossy decoded budget: {ticket.id}")
        tickets.append(ticket)
    return sorted(tickets, key=lambda ticket: ticket.id)


@dataclass(frozen=True)
class Wave:
    name: str
    tickets: tuple[str, ...]
    usd: str


@dataclass(frozen=True)
class Plan:
    base_sha: str
    checks: dict[str, str]
    max_wave_size: int
    max_wave_usd: str
    max_ticket_usd: str
    total_reserved_usd: str
    waves: tuple[Wave, ...]
    # Every pair sharing ownership, in actual execution order, even if a
    # dependency or the budget already forced the separation.
    ownership_moves: tuple[tuple[str, str], ...]
    notice: str = _NOTICE

    def markdown(self) -> str:
        lines = [
            "# Ticket waves",
            "",
            self.notice,
            "",
            f"Base: `{self.base_sha}`",
            f"Total reserved: {self.total_reserved_usd} USD.",
            f"Limits: {self.max_wave_size} tickets, {self.max_wave_usd} USD per wave, "
            f"{self.max_ticket_usd} USD per ticket.",
            "",
        ]
        lines.extend(f"- {key}: {value}" for key, value in self.checks.items())
        for wave in self.waves:
            lines.extend(
                [
                    "",
                    f"## {wave.name} ({wave.usd} USD)",
                    "",
                    ", ".join(f"`{name}`" for name in wave.tickets),
                ]
            )
        lines.extend(["", "## Shared ownership", ""])
        lines.extend(f"- `{later}` after `{first}`" for first, later in self.ownership_moves)
        return "\n".join(lines) + "\n"


def _cap(raw: str) -> Decimal:
    if (
        not is_str(raw)
        or not re.fullmatch(r"[0-9]{1,9}(?:\.[0-9]{1,18})?", raw)
        or Decimal(raw) <= 0
    ):
        raise Refusal("expected positive decimal USD cap")
    return Decimal(raw)


def _lint(ordered: list[WorkTicket], files: tuple[str, ...], label: str) -> TicketLintReport:
    try:
        return lint_tickets(ordered, open_pr_files=files)
    except ValueError:
        raise Refusal(f"invalid {label} path") from None


def plan_ticket_wave(
    tickets: Path,
    *,
    open_pr_files: Path | None = None,
    active_lane_files: Path | None = None,
    frozen_paths: Path | None = None,
    max_wave_size: int = 5,
    max_wave_usd: str = "20",
    max_ticket_usd: str = "4",
) -> Plan:
    """Greedily pack ready tickets in ID order. No live state or git access."""
    if type(max_wave_size) is not int or not 1 <= max_wave_size <= MAX_AGENTS:
        raise Refusal(f"wave size must be 1 through MAX_AGENTS ({MAX_AGENTS})")
    limit, single = _cap(max_wave_usd), _cap(max_ticket_usd)
    ordered = _tickets(tickets)
    prs, lanes = _listing(open_pr_files), _listing(active_lane_files)
    external = (*prs, *lanes)
    patterns = tuple(map(_pattern, _listing(frozen_paths)))
    if len(patterns) > MAX_FROZEN_PATTERNS:
        raise Refusal("too many frozen patterns")
    # lint_tickets collects a diagnostic for every overlapping pair. Bound
    # that expansion even for thousands of files under one owned directory.
    owned = [path for ticket in ordered for path in ticket.owned_files]
    expansion = len(owned) * sum(len(path) + 128 for path in external)
    if expansion + len(external) * sum(map(len, owned)) > MAX_EXPANSION_BYTES:
        raise Refusal("external comparison limit exceeded")
    report = _lint(ordered, prs, "open PR")
    messages: list[str] = []
    if not report.ok:
        grouped: dict[str, set[str]] = {}
        for error in report.errors:
            grouped.setdefault(error.ticket, set()).add(error.code)
        details = [f"{name}: {', '.join(sorted(codes))}" for name, codes in sorted(grouped.items())]
        messages.append("ticket lint: " + "; ".join(details))
    if lanes:
        # Other contract errors are already included in the first report.
        busy = _lint(ordered, lanes, "active lane")
        locked = {e.ticket for e in busy.errors if e.code == "open_pr_overlap"}
        if locked:
            messages.append("active lane overlap: " + ", ".join(sorted(locked)))
    if messages:
        raise Refusal("; ".join(messages))
    different = [t.id for t in ordered if t.base_sha != ordered[0].base_sha]
    if different:
        raise Refusal(f"mixed base commits: differ from {ordered[0].id}: " + ", ".join(different))
    frozen = [t.id for t in ordered if any(_matches(p, f) for f in t.owned_files for p in patterns)]
    if frozen:
        raise Refusal("frozen pattern overlap: " + ", ".join(frozen))
    costs = {t.id: Decimal(str(t.budget.usd)) for t in ordered}
    over = [name for name, usd in costs.items() if usd > min(limit, single)]
    if over:
        raise Refusal("individual ticket exceeds budget: " + ", ".join(over))
    conflicts = {
        frozenset((a.id, b.id))
        for a, b in combinations(ordered, 2)
        if any(overlap(x, y) for x in a.owned_files for y in b.owned_files)
    }
    waves: list[Wave] = []
    done: set[str] = set()
    # At most 60 additions, each at most $4 with up to 34 fractional digits
    # (17 significant float digits with adjusted exponent as small as -18).
    with localcontext(Context(prec=40)):
        reserved = sum(costs.values(), Decimal(0))
        for _ in range(MAX_WAVE_ITERATIONS):
            if len(done) >= len(ordered):
                break
            selected: list[str] = []
            total = Decimal(0)
            for ticket in ordered:
                name = ticket.id
                if name in done or not done.issuperset(ticket.depends_on):
                    continue
                if total + costs[name] > limit or any(
                    frozenset((name, other)) in conflicts for other in selected
                ):
                    continue
                selected.append(name)
                total += costs[name]
                if len(selected) == max_wave_size:
                    break
            if not selected:
                raise Refusal("no schedulable ticket")
            waves.append(Wave(f"wave_{len(waves)}", tuple(selected), format(total, "f")))
            done.update(selected)
        if len(done) < len(ordered):
            raise Refusal("wave iteration limit exceeded")
    sequence = [name for wave in waves for name in wave.tickets]
    moves = tuple(pair for pair in combinations(sequence, 2) if frozenset(pair) in conflicts)
    checks = {
        name: "not checked" if path is None else "checked"
        for name, path in [
            ("open PRs", open_pr_files),
            ("active lanes", active_lane_files),
            ("extra frozen paths", frozen_paths),
        ]
    }
    return Plan(
        ordered[0].base_sha,
        checks,
        max_wave_size,
        max_wave_usd,
        max_ticket_usd,
        format(reserved, "f"),
        tuple(waves),
        moves,
    )


def write_plan(plan: Plan, directory: Path) -> None:
    """Publish each complete file without replacement, in an existing directory."""
    root = Path(directory.anchor or ".")
    outputs = {
        "plan.json": json.dumps(asdict(plan), sort_keys=True, indent=2, allow_nan=False) + "\n",
        "plan.md": plan.markdown(),
    }
    encoded_outputs: dict[str, bytes] = {}
    for name, text in outputs.items():
        data = text.encode("ascii")
        if len(data) > MAX_OUTPUT_BYTES:
            raise Refusal("plan output exceeds byte limit")
        encoded_outputs[name] = data
    with directory_fd(root, directory.relative_to(root)) as parent:
        for name in encoded_outputs:
            try:
                os.stat(name, dir_fd=parent, follow_symlinks=False)
            except FileNotFoundError:
                continue
            raise Refusal("output already exists; retry in a new empty directory")
        for name, data in encoded_outputs.items():
            temp = ".wave-" + secrets.token_hex(16)
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | _O_CLOEXEC
            fd = os.open(temp, flags, 0o600, dir_fd=parent)
            try:
                with os.fdopen(fd, "wb", closefd=False) as stream:
                    stream.write(data)
                    stream.flush()
                    os.fsync(fd)
                os.close(fd)
                fd = -1
                os.link(temp, name, src_dir_fd=parent, dst_dir_fd=parent, follow_symlinks=False)
            finally:
                if fd >= 0:
                    os.close(fd)
                with contextlib.suppress(FileNotFoundError):
                    os.unlink(temp, dir_fd=parent)
        best_effort_fsync_dir(parent)
