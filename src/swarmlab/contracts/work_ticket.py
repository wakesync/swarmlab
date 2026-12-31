"""Work tickets: small code changes with fixed files, a fixed check and a fixed proof.

A ``WorkTicket`` is a planner's description of one change. It is unrelated to
``JobTicket`` (``contracts.ticket``), which is a signed worker permit.

Constructing or decoding a ticket checks field types and bounds only. Path,
command, proof and dependency rules need the whole set plus outside facts such
as open pull requests, so they live in :func:`lint_tickets`. Callers must not
admit a ticket unless its report is ``ok``.

The linter reads ticket data only. It cannot tell whether a path exists, whether
a mutation applies, or whether a proof behaves as declared at ``base_sha``.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Hashable, Iterable, Sequence
from dataclasses import dataclass as plain_dataclass
from enum import StrEnum
from itertools import combinations
from pathlib import Path
from typing import Annotated, Any, cast

import yaml
from pydantic import ConfigDict, Field, StringConstraints, TypeAdapter, ValidationError
from pydantic.dataclasses import dataclass

from swarmlab.contracts.hashing import canonical_json

__all__ = [
    "FROZEN_NAMES",
    "FROZEN_PATHS",
    "MAX_TICKET_ATTEMPTS",
    "MAX_TICKET_USD",
    "MIN_SPEEDUP_PERCENT",
    "ProofRule",
    "TicketBudget",
    "TicketFileError",
    "TicketKind",
    "TicketLintError",
    "TicketLintReport",
    "TicketMutation",
    "TicketProof",
    "TicketRisk",
    "TicketStop",
    "WorkTicket",
    "covers_pytest_target",
    "decode_ticket",
    "is_frozen_name",
    "is_frozen_path",
    "is_pytest_target",
    "is_repository_path",
    "is_sensitive_path",
    "lint_payloads",
    "lint_tickets",
    "load_ticket_payloads",
    "parse_open_pr_files",
    "parse_ticket_text",
    "ticket_json",
]

MAX_TICKET_USD = 4.0
MAX_TICKET_ATTEMPTS = 3
MIN_SPEEDUP_PERCENT = 30
_MAX_FILE_BYTES = 1_048_576

# No ticket may own these, whatever its risk. A directory covers everything below it.
FROZEN_PATHS: tuple[str, ...] = (
    ".github",
    ".smithers",
    "problems",
    "pyproject.toml",
    "scripts/arch_lint.py",
    "scripts/build_swarmlab_ticket_rootfs.py",
    "scripts/check_quint.py",
    "scripts/check_spec_drift.py",
    "scripts/docs_check.py",
    "scripts/gate.py",
    "scripts/interrogate.py",
    "scripts/spec_lock.py",
    "scripts/swarmlab_ticket_verifier.py",
    "scripts/ticket_rootfs",
    "shadow-stack.toml",
    "src/swarmlab/adapters/_flashprove_verifier.py",
    "src/swarmlab/cli.py",
    "src/swarmlab/cluster/_ticket_bounded.py",
    "src/swarmlab/cluster/live_gate.py",
    "src/swarmlab/cluster/ticket_agent.py",
    "src/swarmlab/cluster/ticket_batch.py",
    "src/swarmlab/cluster/ticket_git.py",
    "src/swarmlab/cluster/ticket_metrics.py",
    "src/swarmlab/cluster/ticket_publisher.py",
    "src/swarmlab/cluster/ticket_review.py",
    "src/swarmlab/cluster/ticket_session.py",
    "src/swarmlab/cluster/ticket_store.py",
    "src/swarmlab/cluster/ticket_swarm.py",
    "src/swarmlab/common",
    "src/swarmlab/contracts/witness_output.py",
    "src/swarmlab/contracts/work_ticket.py",
    "src/swarmlab/core/firecracker_thin_handoff.py",
    "src/swarmlab/core/live_gate.py",
    "src/swarmlab/core/sandbox_witness.py",
    "src/swarmlab/harness/live_agent.py",
    "src/swarmlab/sandbox/_bounded.py",
    "src/swarmlab/sandbox/_oracle.py",
    "src/swarmlab/sandbox/anti_vacuity.py",
    "src/swarmlab/sandbox/dst_oracle.py",
    "src/swarmlab/sandbox/firecracker.py",
    "src/swarmlab/sandbox/openswarm.py",
    "src/swarmlab/sandbox/patch_guard.py",
    "src/swarmlab/sandbox/protocol.py",
    "src/swarmlab/sandbox/scan.py",
    "src/swarmlab/sandbox/ticket_checker.py",
    "src/swarmlab/sandbox/ticket_verifier.py",
    "src/swarmlab/sandbox/witness.py",
    "src/swarmlab/telemetry/_support_bounded.py",
    "src/swarmlab/telemetry/scrubber.py",
    "uv.lock",
)
# Frozen in every directory: each can change how a check collects, configures or runs.
FROZEN_NAMES: frozenset[str] = frozenset(
    {
        ".coveragerc",
        ".gitattributes",
        ".pytest.ini",
        ".pytest.toml",
        ".ruff.toml",
        "conftest.py",
        "pyproject.toml",
        "pyrightconfig.json",
        "pytest.ini",
        "pytest.toml",
        "ruff.toml",
        "setup.cfg",
        "setup.py",
        "sitecustomize.py",
        "tox.ini",
        "usercustomize.py",
        "uv.toml",
    }
)
# Auth, sandbox, verifier, CI and secret code whose names do not give it away.
_SENSITIVE_PATHS = (
    "justfile",
    "scripts",
    "specs",
    "src/swarmlab/cluster/config.py",
    "src/swarmlab/cluster/coordinator.py",
    "src/swarmlab/cluster/evidence_outbox.py",
    "src/swarmlab/cluster/redemption.py",
    "src/swarmlab/cluster/service_guard.py",
    "src/swarmlab/cluster/worker_daemon.py",
    "src/swarmlab/rlvr/env_server.py",
)
_SENSITIVE_WORD = re.compile(
    r"(?<![a-z0-9])(?:"
    r"auth|authn|authz|oauth|jwt|tokens?|ed25519|ticket|jobticket|gateway|"
    r"sandbox|firecracker|jail|jailer|pep|egress|envoy|cedar|policies|"
    r"verifier|verify|witness|oracle|ci|"
    r"secrets?|credentials?|scrub|scrubber|env|keys?|pem"
    r")(?![a-z0-9])"
)

_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")
_SHA = r"^(?:[0-9a-f]{40}|[0-9a-f]{64})$"
# The same character set the patch guard accepts in a diff.
_PATH = re.compile(r"[A-Za-z0-9_+./@-]+")
_PYTEST_NODE = re.compile(
    r"(?P<file>tests/(?:[A-Za-z0-9_]+/)*test_[A-Za-z0-9_]+\.py)"
    r"(?P<name>(?:::[A-Za-z_][A-Za-z0-9_]*)+(?:\[[^\[\]\x00-\x1f\x7f]+\])?)?"
)
_CHECK_FORMS = (
    "pytest <tests/.../test_x.py[::name]>..., ruff check [path...], "
    "ruff format --check [path...], pyright [path...], python3 -B scripts/arch_lint.py"
)

_CONFIG = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

type Text = Annotated[str, StringConstraints(min_length=1, max_length=8192, pattern=r"\S")]
type Count = Annotated[int, Field(ge=1, le=1_000_000_000)]


class TicketKind(StrEnum):
    """What the ticket changes. Selects the proof it must carry."""

    BUGFIX = "bugfix"
    NEW_TEST = "new_test"
    TEST_SPEED = "test_speed"
    DOCS = "docs"
    REFACTOR = "refactor"


class TicketRisk(StrEnum):
    NORMAL = "normal"
    SENSITIVE = "sensitive"


class ProofRule(StrEnum):
    """The evidence each kind owes beyond a passing check."""

    FAILS_ON_BASE = "fails_on_base"
    CATCHES_MUTATIONS = "catches_mutations"
    SAME_TESTS_FASTER = "same_tests_faster"
    CLAIMS_MATCH_CODE = "claims_match_code"
    BEHAVIOR_UNCHANGED = "behavior_unchanged"


@dataclass(frozen=True, config=_CONFIG)
class TicketMutation:
    """Replace ``old`` with ``new`` in ``path``. The ticket's tests must then fail.

    ``old`` should occur exactly once at ``base_sha``. The linter cannot check that.
    """

    path: Text
    old: Text
    new: str


@dataclass(frozen=True, config=_CONFIG)
class TicketProof:
    """Kind-specific evidence. Fields the rule does not use must stay empty.

    ``command`` is a pytest argument list: the new test for a bugfix, the timed
    tests for a speedup, or the untouched behavior tests for a refactor.
    ``claims`` are facts that must hold, such as an unchanged state count.
    """

    rule: ProofRule
    command: tuple[Text, ...] = ()
    mutations: tuple[TicketMutation, ...] = ()
    claims: tuple[Text, ...] = ()
    min_speedup_percent: Annotated[int, Field(ge=0, le=99)] = 0


@dataclass(frozen=True, config=_CONFIG)
class TicketBudget:
    """Hard limits for the ticket. ``usd`` is list-price equivalent."""

    turns: Count
    tokens: Count
    wall_seconds: Count
    usd: Annotated[float, Field(gt=0, le=MAX_TICKET_USD)]
    attempts: Annotated[int, Field(ge=1, le=MAX_TICKET_ATTEMPTS)]


@dataclass(frozen=True, config=_CONFIG)
class TicketStop:
    """When to stop: ``success``, or any ``report`` condition (report, do not improvise)."""

    success: Text
    report: Annotated[tuple[Text, ...], Field(min_length=1)]


@dataclass(frozen=True, config=_CONFIG)
class WorkTicket:
    """One observable change against ``base_sha``. Every field is required."""

    id: Annotated[str, StringConstraints(pattern=rf"^{_ID.pattern}$")]
    goal: Text
    why: Text
    kind: TicketKind
    base_sha: Annotated[str, StringConstraints(pattern=_SHA)]
    owned_files: tuple[str, ...]
    read_first: tuple[str, ...]
    depends_on: tuple[str, ...]
    check: tuple[str, ...]
    proof: TicketProof
    budget: TicketBudget
    stop_when: TicketStop
    risk: TicketRisk


@plain_dataclass(frozen=True, order=True)
class TicketLintError:
    """One violation. ``ticket`` is the ticket ID, or its file position if the ID is unusable."""

    ticket: str
    code: str
    field: str
    message: str


@plain_dataclass(frozen=True)
class TicketLintReport:
    """Sorted lint result for one ticket set."""

    tickets: tuple[str, ...]
    errors: tuple[TicketLintError, ...]

    @property
    def ok(self) -> bool:
        return not self.errors

    @property
    def codes(self) -> frozenset[str]:
        return frozenset(error.code for error in self.errors)

    def to_json(self) -> dict[str, object]:
        return {
            "ok": self.ok,
            "tickets": list(self.tickets),
            "errors": [
                {
                    "ticket": error.ticket,
                    "code": error.code,
                    "field": error.field,
                    "message": error.message,
                }
                for error in self.errors
            ],
        }


class TicketFileError(ValueError):
    """A ticket or open-PR file cannot be read as data at all."""


# Which proof fields each kind must fill. All others must be empty.
_PROOFS: dict[TicketKind, tuple[ProofRule, frozenset[str]]] = {
    TicketKind.BUGFIX: (ProofRule.FAILS_ON_BASE, frozenset({"command"})),
    TicketKind.NEW_TEST: (ProofRule.CATCHES_MUTATIONS, frozenset({"mutations"})),
    TicketKind.TEST_SPEED: (
        ProofRule.SAME_TESTS_FASTER,
        frozenset({"command", "mutations", "claims", "min_speedup_percent"}),
    ),
    TicketKind.DOCS: (ProofRule.CLAIMS_MATCH_CODE, frozenset({"claims"})),
    TicketKind.REFACTOR: (ProofRule.BEHAVIOR_UNCHANGED, frozenset({"command"})),
}

_ADAPTER: TypeAdapter[WorkTicket] = TypeAdapter(WorkTicket)

type _Emit = Callable[[str, str, str], None]


def _path_problem(path: str) -> tuple[str, str] | None:
    """Return (code, reason) unless ``path`` is one exact repository-relative file path."""
    if any(char in path for char in "*?["):
        return "glob", "globs are not allowed, name each file"
    if path.startswith(("/", "~")) or re.match(r"[A-Za-z]:", path):
        return "absolute_path", "path must be relative to the repository root"
    parts = path.split("/")
    if ".." in parts:
        return "path_traversal", "path must not contain '..'"
    if (
        not _PATH.fullmatch(path)
        or len(path) > 4094
        # Ruff reads "@file" as a file of extra arguments, so "@" is as unsafe as "-".
        or path.startswith(("-", "@"))
        or any(part.casefold() in ("", ".", ".git") for part in parts)
    ):
        return "invalid_path", "not an exact repository file path"
    return None


def _repository_paths(paths: Iterable[str], label: str) -> tuple[str, ...]:
    """Drop trailing slashes. Raise ``ValueError`` on a path that could never match a file."""
    result: list[str] = []
    for raw in paths:
        path = raw.rstrip("/")
        if problem := _path_problem(path):
            raise ValueError(f"invalid {label} {raw!r}: {problem[1]}")
        result.append(path)
    return tuple(result)


def _overlaps(left: str, right: str) -> bool:
    """True for the same path or when one contains the other, ignoring case."""
    a, b = left.casefold().rstrip("/") + "/", right.casefold().rstrip("/") + "/"
    return a.startswith(b) or b.startswith(a)


def is_repository_path(path: str) -> bool:
    """True if ``path`` is one exact repository-relative path that no tool reads as an option."""
    return _path_problem(path) is None


def is_frozen_name(path: str) -> bool:
    """True if the file name of ``path`` is frozen in every directory."""
    return path.casefold().rsplit("/", 1)[-1] in FROZEN_NAMES


def is_frozen_path(path: str, frozen: Iterable[str] = FROZEN_PATHS) -> bool:
    """True if ``path`` has a frozen name or overlaps one of the ``frozen`` paths."""
    return is_frozen_name(path) or any(_overlaps(path, item) for item in frozen)


def is_sensitive_path(path: str) -> bool:
    """True if ``path`` contains a ``_SENSITIVE_WORD`` or overlaps one of ``_SENSITIVE_PATHS``.

    Tests follow the same rule and are not linked to the code they cover.
    ``tests/test_sandbox_witness.py`` is sensitive by its words, but
    ``tests/test_coordinator_leases.py`` is not: ``coordinator.py`` is listed only as a path.
    """
    return _SENSITIVE_WORD.search(path.casefold()) is not None or any(
        _overlaps(path, sensitive) for sensitive in _SENSITIVE_PATHS
    )


def is_pytest_target(target: str) -> bool:
    """True if ``target`` is a ``tests/.../test_*.py`` file or a node ID inside one."""
    return _PYTEST_NODE.fullmatch(target) is not None


def _is_test_file(path: str) -> bool:
    match = _PYTEST_NODE.fullmatch(path)
    return match is not None and match["name"] is None


def _pytest_nodes(argv: Sequence[str]) -> tuple[str, ...]:
    """Return the nodes of an allowed pytest command, or nothing."""
    if len(argv) < 2 or argv[0] != "pytest":
        return ()
    nodes = tuple(argv[1:])
    return nodes if all(map(is_pytest_target, nodes)) else ()


def _node_file(node: str) -> str:
    return node.partition("::")[0]


def covers_pytest_target(selected: str, node: str) -> bool:
    """True if running ``selected`` also runs ``node``."""
    return node == selected or node.startswith((f"{selected}::", f"{selected}["))


def _check_allowed(argv: tuple[str, ...]) -> bool:
    if _pytest_nodes(argv) or argv == ("python3", "-B", "scripts/arch_lint.py"):
        return True
    for prefix in (("ruff", "check"), ("ruff", "format", "--check"), ("pyright",)):
        if argv[: len(prefix)] == prefix:
            # Path rules reject a leading "-" or "@", so no option can follow the prefix.
            return all(map(is_repository_path, argv[len(prefix) :]))
    return False


def _lint_paths(paths: tuple[str, ...], field: str, emit: _Emit) -> None:
    for path in paths:
        if problem := _path_problem(path):
            emit(problem[0], field, f"{path!r}: {problem[1]}")
    # Sorted, so the reported pair does not depend on list order.
    for left, right in combinations(sorted(paths), 2):
        if left.casefold() == right.casefold():
            emit("duplicate_path", field, f"{left!r} is listed more than once")
        elif _overlaps(left, right):
            emit("path_overlap", field, f"{left!r} overlaps {right!r}")


def _lint_owned(
    ticket: WorkTicket, frozen: Sequence[str], open_pr_files: Sequence[str], emit: _Emit
) -> None:
    if not ticket.owned_files:
        emit("empty_owned_files", "owned_files", "at least one file is required")
    _lint_paths(ticket.owned_files, "owned_files", emit)
    _lint_paths(ticket.read_first, "read_first", emit)
    for path in ticket.owned_files:
        if _path_problem(path):
            continue
        for other in ticket.read_first:
            if _overlaps(path, other):
                emit("owned_read_overlap", "read_first", f"{other!r} overlaps owned {path!r}")
        if is_frozen_path(path, frozen):
            emit("frozen_path", "owned_files", f"{path!r} is frozen")
        if ticket.risk is not TicketRisk.SENSITIVE and is_sensitive_path(path):
            emit("sensitive_path", "risk", f"{path!r} requires risk 'sensitive'")
        for other in open_pr_files:
            if _overlaps(path, other):
                emit("open_pr_overlap", "owned_files", f"{path!r} overlaps open PR file {other!r}")


def _lint_scope(ticket: WorkTicket, emit: _Emit) -> None:
    """Stop a ticket from picking a kind whose proof does not cover the files it owns."""
    for path in ticket.owned_files:
        if ticket.kind in (TicketKind.NEW_TEST, TicketKind.TEST_SPEED):
            if not path.startswith("tests/"):
                emit(
                    "kind_scope", "owned_files", f"{ticket.kind} may own only tests/, not {path!r}"
                )
        elif ticket.kind is TicketKind.DOCS and not path.endswith(".md"):
            emit("kind_scope", "owned_files", f"docs may own only .md files, not {path!r}")


def _lint_proof(ticket: WorkTicket, emit: _Emit) -> None:
    kind, proof = ticket.kind, ticket.proof
    rule, required = _PROOFS[kind]
    if proof.rule is not rule:
        emit(
            "proof_rule", "proof.rule", f"{kind} requires {rule.value!r}, not {proof.rule.value!r}"
        )
        return
    values = {
        "command": proof.command,
        "mutations": proof.mutations,
        "claims": proof.claims,
        "min_speedup_percent": proof.min_speedup_percent,
    }
    for name, value in values.items():
        if name in required and not value:
            emit("proof_missing", f"proof.{name}", f"{kind} requires {name}")
        elif name not in required and value:
            emit("proof_unexpected", f"proof.{name}", f"{kind} does not use {name}")

    if kind is TicketKind.TEST_SPEED and 0 < proof.min_speedup_percent < MIN_SPEEDUP_PERCENT:
        emit(
            "proof_speedup",
            "proof.min_speedup_percent",
            f"must be at least {MIN_SPEEDUP_PERCENT}",
        )
    for mutation in proof.mutations:
        if problem := _path_problem(mutation.path):
            emit(problem[0], "proof.mutations", f"{mutation.path!r}: {problem[1]}")
        elif any(_overlaps(mutation.path, path) for path in ticket.owned_files):
            emit("proof_mutation", "proof.mutations", f"{mutation.path!r} is owned by the ticket")
        if mutation.old == mutation.new:
            emit(
                "proof_mutation", "proof.mutations", f"{mutation.path!r}: mutation changes nothing"
            )

    checked = _pytest_nodes(ticket.check)
    if kind is TicketKind.NEW_TEST:
        files = [path for path in ticket.owned_files if _is_test_file(path)]
        if not files:
            emit("proof_scope", "owned_files", "new_test must own a tests/.../test_*.py file")
        for path in files:
            if path not in map(_node_file, checked):
                emit("check_coverage", "check", f"check does not run {path!r}")
    if "command" not in required or not proof.command:
        return

    nodes = _pytest_nodes(proof.command)
    if not nodes:
        emit("proof_command", "proof.command", "must be pytest with named test files or nodes")
    for node in nodes:
        if not any(covers_pytest_target(selected, node) for selected in checked):
            emit("check_coverage", "check", f"check does not run proof test {node!r}")
        file = _node_file(node)
        if kind is TicketKind.REFACTOR:
            # Owning a parent directory or a case variant also owns the test.
            if any(_overlaps(file, path) for path in ticket.owned_files):
                emit(
                    "proof_scope", "proof.command", f"refactor may not own its proof test {node!r}"
                )
        elif file not in ticket.owned_files:
            emit("proof_scope", "proof.command", f"file of {node!r} must be in owned_files")
        if kind is TicketKind.BUGFIX and "::" not in node:
            emit("proof_command", "proof.command", f"{node!r} must name the new test, not a file")


def _cycles(graph: dict[str, tuple[str, ...]]) -> set[tuple[str, ...]]:
    """Return a shortest cycle through each ticket that has one, rotated to its smallest ID."""
    found: set[tuple[str, ...]] = set()
    for start in graph:
        parents: dict[str, str] = {}
        queue = [start]
        for node in queue:
            for dep in graph.get(node, ()):
                if dep not in parents:
                    parents[dep] = node
                    queue.append(dep)
            if start in parents:
                break
        if start not in parents:
            continue
        path = [start]
        while (node := parents[path[-1]]) != start:
            path.append(node)
        path.reverse()
        first = path.index(min(path))
        found.add(tuple(path[first:] + path[:first]))
    return found


def lint_tickets(
    tickets: Sequence[WorkTicket],
    *,
    open_pr_files: Iterable[str] = (),
    extra_frozen_paths: Iterable[str] = (),
) -> TicketLintReport:
    """Check a complete ticket set. Extra frozen paths add to the built-in list.

    Tickets may share an owned file: the scheduler's file locks keep them apart.
    Raises ``ValueError`` if an open-PR or extra frozen path is not an exact repository path.
    """
    frozen = (*FROZEN_PATHS, *_repository_paths(extra_frozen_paths, "frozen path"))
    open_files = tuple(sorted(set(_repository_paths(open_pr_files, "open PR file"))))
    errors: set[TicketLintError] = set()

    if not tickets:
        errors.add(TicketLintError("", "empty_set", "tickets", "no tickets to lint"))
    ids = {ticket.id for ticket in tickets}
    by_name: dict[str, list[str]] = {}
    graph: dict[str, tuple[str, ...]] = {}
    for ticket in tickets:
        by_name.setdefault(ticket.id.casefold(), []).append(ticket.id)
        # Tickets that share an ID pool their dependencies, so none can hide a cycle.
        graph[ticket.id] = tuple(sorted({*graph.get(ticket.id, ()), *ticket.depends_on}))

        def emit(code: str, field: str, message: str, ticket_id: str = ticket.id) -> None:
            errors.add(TicketLintError(ticket_id, code, field, message))

        for dep in ticket.depends_on:
            if dep not in ids:
                emit("missing_dependency", "depends_on", f"{dep!r} is not in the ticket set")
        if len(set(ticket.depends_on)) != len(ticket.depends_on):
            emit("duplicate_dependency", "depends_on", "a dependency is listed more than once")
        if not _check_allowed(ticket.check):
            emit("check_not_allowed", "check", f"allowed forms: {_CHECK_FORMS}")
        _lint_owned(ticket, frozen, open_files, emit)
        _lint_scope(ticket, emit)
        _lint_proof(ticket, emit)

    # Branch names use the ID, so IDs that differ only by case also collide.
    for group in by_name.values():
        if len(group) > 1:
            names = ", ".join(map(repr, sorted(group)))
            message = f"IDs must be unique, ignoring case: {names}"
            errors.add(TicketLintError(min(group), "duplicate_id", "id", message))
    for cycle in _cycles(graph):
        route = " -> ".join((*cycle, cycle[0]))
        errors.add(TicketLintError(cycle[0], "dependency_cycle", "depends_on", route))
    return TicketLintReport(tuple(sorted(ticket.id for ticket in tickets)), tuple(sorted(errors)))


def decode_ticket(payload: object) -> WorkTicket:
    """Decode plain JSON-style data strictly. Raises ``ValueError`` on any mismatch."""
    try:
        # JSON mode lets strict validation read arrays as tuples and strings as enums.
        raw = json.dumps(payload, allow_nan=False)
    except (TypeError, RecursionError) as exc:
        raise ValueError("ticket contains a value JSON cannot represent") from exc
    return _ADAPTER.validate_json(raw)


def ticket_json(ticket: WorkTicket) -> str:
    """Render the canonical JSON form accepted by :func:`decode_ticket`."""
    return canonical_json(_ADAPTER.dump_python(ticket, mode="json"))


def lint_payloads(
    payloads: Sequence[tuple[str, object]],
    *,
    open_pr_files: Iterable[str] = (),
    extra_frozen_paths: Iterable[str] = (),
) -> TicketLintReport:
    """Decode and lint ``(source, data)`` pairs.

    Set rules need every ticket, so they run only once all tickets decode.
    """
    tickets: list[WorkTicket] = []
    names: list[str] = []
    errors: set[TicketLintError] = set()
    codes = {"missing": "missing_field", "unexpected_keyword_argument": "unknown_field"}
    for source, payload in payloads:
        name = source
        if isinstance(payload, dict):
            raw_id = cast(dict[object, object], payload).get("id")
            if isinstance(raw_id, str) and _ID.fullmatch(raw_id):
                name = raw_id
        names.append(name)
        try:
            tickets.append(decode_ticket(cast(object, payload)))
        except ValidationError as exc:
            for item in exc.errors(include_url=False, include_context=False, include_input=False):
                field = ".".join(str(part) for part in item["loc"])
                code = codes.get(item["type"], "invalid_field")
                errors.add(TicketLintError(name, code, field, item["msg"]))
        except ValueError as exc:
            errors.add(TicketLintError(name, "invalid_field", "", str(exc)))
    if errors:
        return TicketLintReport(tuple(sorted(names)), tuple(sorted(errors)))
    return lint_tickets(tickets, open_pr_files=open_pr_files, extra_frozen_paths=extra_frozen_paths)


def _unique_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate key in JSON object")
    return result


class _StrictLoader(yaml.SafeLoader):
    """Safe YAML without duplicate keys (which hide content) or aliases (which can explode)."""

    def __init__(self, stream: str) -> None:
        super().__init__(stream)
        self._composed: dict[int, yaml.Node] = {}

    def compose_node(self, parent: yaml.Node | None, index: int) -> yaml.Node | None:
        node = super().compose_node(parent, index)
        if node is not None:
            # An alias returns the node object of its anchor again.
            if id(node) in self._composed:
                raise yaml.YAMLError("YAML aliases are not allowed")
            self._composed[id(node)] = node
        return node

    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict[Hashable, Any]:
        result = super().construct_mapping(node, deep=deep)
        if len(result) != len(node.value):
            raise yaml.YAMLError("duplicate key in YAML mapping")
        return result


def _parse(text: str, source: str, *, is_yaml: bool) -> object:
    try:
        if is_yaml:
            return cast(object, yaml.load(text, Loader=_StrictLoader))
        return cast(object, json.loads(text, object_pairs_hook=_unique_pairs))
    except RecursionError as exc:
        raise TicketFileError(f"{source}: cannot parse: nesting too deep") from exc
    except (yaml.YAMLError, ValueError) as exc:
        raise TicketFileError(f"{source}: cannot parse: {exc}") from exc
    except (LookupError, AttributeError, TypeError, OverflowError) as exc:
        # PyYAML leaks these for a scalar that does not fit its tag, such as "!!bool maybe".
        raise TicketFileError(f"{source}: cannot parse: malformed value ({exc})") from exc


def parse_ticket_text(
    text: str, source: str, *, is_yaml: bool = False
) -> tuple[tuple[str, object], ...]:
    """Read one ticket, or a set written as ``{"tickets": [...]}``, without validating it."""
    data = _parse(text, source, is_yaml=is_yaml)
    if not isinstance(data, dict):
        raise TicketFileError(f"{source}: expected a ticket or a 'tickets' list")
    document = cast(dict[object, object], data)
    if "tickets" not in document:
        return ((source, document),)
    items = document["tickets"]
    if len(document) != 1 or not isinstance(items, list) or not items:
        raise TicketFileError(f"{source}: 'tickets' must be a non-empty list and the only key")
    return tuple(
        (f"{source}[{index}]", item) for index, item in enumerate(cast(list[object], items))
    )


def _read(path: Path) -> str:
    try:
        with path.open("rb") as handle:
            raw = handle.read(_MAX_FILE_BYTES + 1)
        if len(raw) > _MAX_FILE_BYTES:
            raise TicketFileError(f"{path.name}: larger than {_MAX_FILE_BYTES} bytes")
        return raw.decode("utf-8")
    except OSError as exc:
        raise TicketFileError(f"cannot read {path}: {exc.strerror}") from exc
    except UnicodeDecodeError as exc:
        raise TicketFileError(f"{path.name}: not UTF-8") from exc


def load_ticket_payloads(path: Path) -> tuple[tuple[str, object], ...]:
    """Read a .json, .yaml or .yml file, or every such file directly inside a directory."""
    suffixes = (".json", ".yaml", ".yml")
    files = [path]
    try:
        if path.is_dir():
            files = sorted(item for item in path.iterdir() if item.suffix in suffixes)
    except OSError as exc:
        raise TicketFileError(f"cannot read {path}: {exc.strerror}") from exc
    if not files:
        raise TicketFileError(f"no ticket files in {path}")
    payloads: list[tuple[str, object]] = []
    for file in files:
        if file.suffix not in suffixes:
            raise TicketFileError(f"{file.name}: expected one of {', '.join(suffixes)}")
        payloads += parse_ticket_text(_read(file), file.name, is_yaml=file.suffix != ".json")
    return tuple(payloads)


def parse_open_pr_files(path: Path) -> tuple[str, ...]:
    """Read open-PR files: a JSON list, a JSON object of PR to list, or one path per line.

    An empty file is an error, so a failed listing command cannot pass as "no open PRs".
    Write ``[]`` when there are none. Surrounding whitespace and trailing slashes are
    dropped, and blank lines are skipped. Any other inexact path is an error, because it
    would silently match nothing.
    """
    text = _read(path)
    if not text.strip():
        raise TicketFileError(f"{path.name}: empty, use [] for no open PR files")
    files: list[str] = []
    if text.lstrip()[0] not in "[{":
        files = [line.strip() for line in text.splitlines() if line.strip()]
    else:
        data = _parse(text, path.name, is_yaml=False)
        groups = list(cast(dict[str, object], data).values()) if isinstance(data, dict) else [data]
        for group in groups:
            if not isinstance(group, list):
                raise TicketFileError(f"{path.name}: expected lists of file paths")
            for item in cast(list[object], group):
                if not isinstance(item, str):
                    raise TicketFileError(f"{path.name}: file paths must be strings")
                files.append(item.strip())
    try:
        return _repository_paths(files, "open PR file")
    except ValueError as exc:
        raise TicketFileError(f"{path.name}: {exc}") from exc
