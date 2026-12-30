"""Seeded simulation of the real ``FleetRunner`` with its real board, ledger, agent and clients.

Two things are fake, both at the HTTP transport (``urllib`` opener) of a real client:

- the model endpoint behind ``OpenAICompatibleLLMClient``, which keeps the true bill, and
- the worker daemon behind ``RemoteWorkerClient``: a VM that holds one number, and its Witness.

``InProcessGate`` runs the real patch guard without its subprocess. Everything else is
production code on real SQLite files. Slots hand a baton to each other at every model or
worker request, so a seed fixes the interleaving. The ``meter`` campaign also switches between
the lines of ``FleetBudget``. A crash is a SIGKILL at a chosen SQL statement.

``Books`` is the money oracle: what the endpoint billed, plus the most it could still bill for
the open requests. It never asks the meter. All processes of a run share one, because they share
one budget: a call that a killed process left open stays charged at its ceiling.

A process killed while it registers its budget leaves a run ID that is refused on purpose.
``crash_campaign`` accepts that end only if no money can have been spent, see ``never_enrolled``.
The bill above a reservation is lost if the process is killed before it is saved. That is the only
allowance for missing money, see ``Books.killed_before_settlement``. There is no other tolerance:
the durable totals have to be exact after each process, and a new one may not change them.
``unsaved`` and ``saved`` kill immediately before and after the commit of such a bill.

With ``ONE_RUNNER_PER_RUN`` a replaced runner
starts no episode and no model call any more, but the bill of a call that was open has to be booked.

    python -B tests/dst_fleet_sim.py fleet|crash|unsaved|saved|reservation|meter FIRST_SEED [LAST_SEED]
"""

from __future__ import annotations

import hashlib
import io
import json
import random
import re
import signal
import sqlite3
import sys
import threading
import time
import urllib.error
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from email.message import Message
from fractions import Fraction
from pathlib import Path
from types import FrameType
from typing import Any

from dst_board_sim import (
    COMMIT,
    FORK,
    KEY,
    ONE_RUNNER_PER_RUN,
    WAIT_S,
    Campaign,
    Hooks,
    Plan,
    Row,
    Violation,
    audit_chains,
    hook_connections,
    main,
    one_live_owner,
    query,
    require,
    start,
    stop,
)
from swarmlab.cluster.config import InferenceGatewayConfig
from swarmlab.cluster.fleet_board import FleetBoardConfig
from swarmlab.cluster.fleet_budget import FleetBudgetError
from swarmlab.cluster.fleet_runner import FleetConfig, FleetRunner, FleetTask, NodePool
from swarmlab.cluster.gateway_lease import GatewayRoute, GatewaySlotLease, GatewaySlotPool
from swarmlab.cluster.inference_gateway import InferenceGatewayServer
from swarmlab.cluster.live_gate import PatchGuardGate
from swarmlab.contracts import MetricDirection, ProblemSpec, VerifierSpec
from swarmlab.harness.live_agent import (
    AgentLimits,
    BudgetMeter,
    ChatClient,
    GateDecision,
    ModelPricing,
    OpenAICompatibleLLMClient,
    RemoteWorkerClient,
    RepoSource,
)

RUN_ID = "dst-run"
PRICE = ModelPricing(1.0, 5.0)  # For the client only. The oracle uses ``price``.
MAX_TOKENS = 64
BASE_SHA = "a" * 40
BASELINE = 1.0
EPS = 1e-9
PROBLEM = ProblemSpec(
    problem_id="dst-toy",
    title="toy",
    description="maximize value.txt",
    repo_url="mirror/toy",
    base_sha=BASE_SHA,
    allowed_paths=("value.txt",),
    verifier=VerifierSpec(
        command=("python3", "check.py"), metric_key="score", direction=MetricDirection.MAXIMIZE
    ),
    baseline_metric=BASELINE,
)


def price(prompt: int, completion: int) -> float:
    """What the endpoint charges, in USD, computed without production code."""
    return (prompt + 5 * completion) / 1_000_000


class InProcessGate(PatchGuardGate):
    """The real guard without its scan subprocess, which costs about a second for each patch."""

    def inspect(self, problem: ProblemSpec, patch_diff: str) -> GateDecision:
        return self._inspect(problem, patch_diff)


class Baton:
    """Exactly one member runs. The seed picks the next one when it parks or leaves."""

    def __init__(self, rng: random.Random) -> None:
        self._rng, self._cond = rng, threading.Condition()
        self._members: set[str] = set()
        self._parked: set[str] = set()
        self._running: str | None = None

    def expect(self, names: Iterable[str]) -> None:
        """Nobody is picked before these have arrived."""
        with self._cond:
            self._members.update(names)

    def _pick(self) -> None:
        if self._running is None and self._parked and self._parked == self._members:
            self._running = self._rng.choice(sorted(self._parked))
            self._cond.notify_all()

    def park(self, name: str) -> None:
        with self._cond:
            if self._running == name:
                self._running = None
            self._parked.add(name)
            self._pick()
            if not self._cond.wait_for(lambda: self._running == name, WAIT_S):
                raise RuntimeError(f"{name} never got the baton")
            self._parked.discard(name)

    def leave(self, name: str) -> None:
        with self._cond:
            self._members.discard(name)
            self._parked.discard(name)
            if self._running == name:
                self._running = None
            self._pick()


# ---------------------------------------------------------------------------
# Money oracle
# ---------------------------------------------------------------------------


type Totals = tuple[float, float, float]  # Spent, held and overrun, in USD.


@dataclass
class Books:
    """What the model endpoint really charged, and from that what the budget has to show.

    A call costs its ceiling, which is what it has to reserve, until its bill is ``booked``.
    """

    ceilings: dict[int, float] = field(default_factory=dict[int, float])
    open: set[int] = field(default_factory=set[int])
    bills: dict[int, float] = field(default_factory=dict[int, float])
    booked: dict[int, float] = field(default_factory=dict[int, float])
    asked: float | None = None  # The reservation that is being made and has no request yet.
    unrequested: list[float] = field(default_factory=list[float])  # Killed at that point.
    overrun_known: bool = False

    def start(self, ceiling: float, cap: float) -> int:
        if self.asked is not None:
            exact = abs(self.asked - ceiling) <= EPS
            require(exact, "budget", f"reserved {self.asked:.6f} for a call of {ceiling:.6f}")
        self.asked = None
        call = len(self.ceilings) + 1
        self.ceilings[call] = ceiling
        self.open.add(call)
        self.check(cap)
        return call

    def finish(self, call: int, bill: float, *, known: bool) -> None:
        self.open.remove(call)
        self.bills[call] = bill
        if known:
            self.booked[call] = bill

    def killed_in_reservation(self, cap: float) -> None:
        """The reservation was committed, unless it was refused. Its request was never sent."""
        if (
            self.asked is not None
            and not self.overruns
            and self.totals[0] + self.asked <= cap + EPS
        ):
            self.unrequested.append(self.asked)

    def killed_before_settlement(self, call: int) -> None:
        """The process was killed before the settlement of ``call`` was committed.

        The call stays charged at its ceiling. If the provider billed less, that is a refund
        nobody gets. If it billed more, this is the one accepted loss, a known limit of P2-BUG-01:
        the budget may show that call at its reserved amount and without an overrun, and a later
        runner may go on. The allowance is the unsaved excess of this call and nothing else.
        """
        self.booked.pop(call, None)

    def _above(self, bills: dict[int, float]) -> dict[int, float]:
        over = {call: bill - self.ceilings[call] for call, bill in bills.items()}
        return {call: excess for call, excess in over.items() if excess > EPS}

    @property
    def overruns(self) -> dict[int, float]:
        """The part of each bill above its ceiling, as far as the budget has to know it."""
        return self._above(self.booked)

    @property
    def unsaved(self) -> dict[int, float]:
        lost = {call: bill for call, bill in self.bills.items() if call not in self.booked}
        return self._above(lost)

    @property
    def totals(self) -> Totals:
        """Exactly what the budget has to show when no call is running."""
        held = sum(c for call, c in self.ceilings.items() if call not in self.booked)
        held += sum(self.unrequested)
        return sum(self.booked.values()) + held, held, sum(self.overruns.values())

    def check(self, cap: float) -> None:
        """The real money: every bill, and the most that the open requests can still cost."""
        exposed = sum(self.bills.values()) - sum(self.unsaved.values())
        exposed += sum(self.ceilings[call] for call in self.open)
        if not self.overruns:
            require(exposed <= cap + EPS, "budget", f"up to {exposed:.6f} of {cap:.6f} USD")

    def check_totals(self, totals: Totals) -> None:
        for name, shown, really in zip(
            ("metered", "held", "overrun"), totals, self.totals, strict=True
        ):
            exact = abs(shown - really) <= EPS
            require(exact, "budget", f"{name} {shown:.6f}, really {really:.6f}")

    def check_meter(self, meter: BudgetMeter, cap: float, *, final: bool) -> None:
        spent, reserved = meter.spent_usd, meter.reserved_usd
        if final:
            require(reserved <= EPS, "budget", f"{reserved:.6f} USD still reserved")
            self.check_totals((spent, meter.held_usd, meter.overrun_usd))
        if not self.overruns:
            covered, least = spent + reserved, self.totals[0]
            require(covered <= cap + EPS, "budget", f"{spent:.6f} + {reserved:.6f} > {cap}")
            require(covered >= least - EPS, "budget", f"metered {covered:.6f}, really {least:.6f}")


def _budget_rows(root: Path) -> list[list[Fraction]]:
    """Cap, spent, held, calls and overrun as committed. Its statements are never kill points."""
    rows: list[list[Fraction]] = []
    for path in (root / "ledger").glob("ledger.sqlite3.fleet-budget-*.sqlite3"):
        plain: Row = {"factory": sqlite3.Connection}
        if query(path, "SELECT 1 FROM sqlite_master WHERE name = 'budget'", **plain):
            found = query(path, "SELECT body FROM budget", **plain)
            for row in found:
                fields = row["body"].split()
                require(len(fields) in (5, 7), "budget", "invalid budget record size")
                rows.append([Fraction(x) for x in fields[:5]])
    return rows


def durable_totals(root: Path) -> Totals:
    rows = _budget_rows(root)
    require(len(rows) < 2, "budget", "one run has two budgets")
    if not rows:
        return 0.0, 0.0, 0.0
    _cap, spent, held, _calls, overrun = rows[0]
    return float(spent), float(held), float(overrun)


# ---------------------------------------------------------------------------
# The two fake endpoints
# ---------------------------------------------------------------------------


class Reply(io.BytesIO):
    headers: Mapping[str, str] = {}


def _reply(payload: Row) -> Reply:
    return Reply(json.dumps(payload).encode())


def _http_error(url: str, code: int) -> urllib.error.HTTPError:
    return urllib.error.HTTPError(url, code, "refused", Message(), io.BytesIO(b"{}"))


class Transport:
    """Stands in for ``urllib``'s opener inside one real client."""

    def __init__(self, fleet: Fleet, handle: Callable[[str, str, bytes], Reply]) -> None:
        self._fleet, self._handle = fleet, handle

    def open(self, request: Any, timeout: float | None = None) -> Reply:
        try:
            return self._handle(request.get_method(), request.full_url, request.data or b"")
        except (urllib.error.HTTPError, TimeoutError):
            raise  # An injected fault.
        except BaseException as exc:
            # The agent turns any error into a failed episode. The oracle's must survive that.
            self._fleet.failures.append(exc)
            raise


def _patch(value: int) -> str:
    return (
        "diff --git a/value.txt b/value.txt\n--- a/value.txt\n+++ b/value.txt\n"
        f"@@ -1 +1 @@\n-1\n+{value}\n"
    )


def _value(patch: str) -> int:
    found = re.search(r"^\+(-?\d+)$", patch, re.MULTILINE)
    return int(found.group(1)) if found else 1


class Workers:
    """Worker daemons. A session holds the number in ``value.txt``; the Witness prints it."""

    def __init__(self, fleet: Fleet) -> None:
        self.fleet = fleet
        self.sessions: dict[str, int] = {}
        self.names = 0
        self.lock = threading.Lock()

    def client(self, url: str) -> RemoteWorkerClient:
        client = RemoteWorkerClient(url)
        vars(client)["_opener"] = Transport(self.fleet, self.handle)
        return client

    def handle(self, method: str, url: str, data: bytes) -> Reply:
        node, _, path = url.removeprefix("http://").partition("/")
        body: Row = json.loads(data) if data else {}
        who = {"node": node, "daemon_id": f"daemon-{node}"}
        if path == "v1/health":
            free = {"vcpus": 12, "ram_free_mib": 9_000, "ramdisk_free_mib": 9_000}
            room = {"active_sessions": 0, "max_sessions": 64, "verify_slots": 64}
            return _reply({"ok": True, **who, **free, **room, "snapshots_cached": []})
        if path == "v1/verify":
            return _reply({**who, **self._verify(node, url, body)})
        self.fleet.handover()
        if path == "v1/sessions":
            if self.fleet.fault("vm_down"):
                raise _http_error(url, 500)
            with self.lock:
                self.names += 1
                name = f"s{self.names}"
            self.sessions[name] = _value(body.get("seed_patch") or "")
            timing = {"guest_cid": 3, "boot_ms": 1.0, "restored_from_snapshot": True}
            return _reply({"session_id": name, **who, **timing})
        session, _, action = path.removeprefix("v1/sessions/").partition("/")
        if action == "exec":
            self.sessions[session] = int(body["cmd"].split()[1])
            return _reply({"exit_code": 0, "stdout": "ok", "stderr": "", "elapsed_ms": 1.0})
        if action == "diff":
            value = self.sessions[session]
            diff = _patch(value) if value != 1 else ""
            files = ["value.txt"] if diff else []
            return _reply({"diff": diff, "changed_files": files, "base_sha": BASE_SHA})
        assert method == "DELETE", path
        del self.sessions[session]
        return _reply({"ok": True})

    def _verify(self, node: str, url: str, body: Row) -> Row:
        value = _value(body["patch"])
        if value % 10 == 9:  # The number itself says that the Witness is down for it.
            raise _http_error(url, 500)
        receipt = {
            "run_id": hashlib.sha256(body["request_nonce"].encode()).hexdigest()[:32],
            "node": node,
            "exit_code": int(value < 0),
            "stdout": json.dumps({"score": value}) + "\n",
            "stderr": "",
            "vm_wall_ms": 1.0,
            "total_ms": 1.0,
            "timed_out": False,
            "network_mode": "none",
            "rootfs_read_only": True,
            "guest_uid": 1000,
            "network_interfaces": 0,
            "firecracker_rc": 0,
        }
        return {
            "environment_digest": "e" * 64,
            "base_sha": body["base_sha"],
            "patch_sha256": hashlib.sha256(body["patch"].encode()).hexdigest(),
            "verify_cmd_sha256": hashlib.sha256(body["verify_cmd"].encode()).hexdigest(),
            "runner_receipt": receipt,
            "security_acceptance": True,
        }


class Models:
    """The model endpoint. It bills every request it serves, also when the reply gets lost."""

    def __init__(self, fleet: Fleet) -> None:
        self.fleet = fleet

    def client(self, index: int, token: str, headers: Mapping[str, str]) -> ChatClient:
        client = OpenAICompatibleLLMClient(
            "http://model",
            "dst-model",
            api_key=token,
            pricing=PRICE,
            max_tokens=MAX_TOKENS,
            extra_headers=headers,
        )
        vars(client)["_opener"] = Transport(
            self.fleet, lambda _method, url, data: self.serve(index, url, data)
        )
        return client

    def serve(self, index: int, url: str, data: bytes) -> Reply:
        fleet, rng = self.fleet, self.fleet.rng
        body = json.loads(data)
        # No tokenizer makes more than one token out of one byte.
        most, ceiling = len(data), body["max_tokens"]
        # A call also reserves 256 tokens, and 16 for each message, for the framing.
        call = fleet.start_call(price(most + 256 + 16 * len(body["messages"]), ceiling))
        # Counted by runner: the books number the calls of all of them.
        overrun = fleet.overrun_at == fleet.calls
        fleet.handover()
        kind = rng.choices(("ok", "refused", "lost", "garbage"), (80, 6, 10, 4))[0]
        if overrun:
            kind = "overrun"
        fleet.counts[f"model_{kind}"] += 1
        usage: Row = {
            "prompt_tokens": rng.randint(most // 4, most),
            "completion_tokens": rng.randint(1, ceiling),
        }
        bill = 0.0 if kind == "refused" else price(*usage.values())
        if kind == "overrun":
            bill = 10 * price(most, ceiling)
        priced = rng.randrange(4)
        if priced == 0 and kind == "ok":
            usage = {}  # The reply is fine, but nobody says what it cost.
            fleet.counts["model_unpriced"] += 1
        elif priced == 1 or kind == "overrun":
            usage["cost"] = bill
        fleet.finish_call(call, bill, known=bool(usage) and kind not in ("lost", "garbage"))
        fleet.handover()
        # Nobody else runs until this client has booked the reply.
        fleet.books.overrun_known |= kind == "overrun"
        fleet.trace("call", index, kind, round(bill, 9))
        if kind == "refused":
            raise _http_error(url, 422)
        if kind == "lost":
            raise TimeoutError
        if kind == "garbage":
            return Reply(b"{")
        message = fleet.next_message(index)
        return _reply({"model": "dst-model", "choices": [{"message": message}], "usage": usage})


# ---------------------------------------------------------------------------
# One FleetRunner under test
# ---------------------------------------------------------------------------


@dataclass
class Finished:
    index: int
    status: str
    verdict: str | None
    attempt: str | None
    promoted: bool
    fenced: bool


class Fleet:
    """One process or generation of the run: a real runner, its endpoints and its books."""

    def __init__(
        self,
        name: str,
        root: Path,
        rng: random.Random,
        *,
        slots: int,
        episodes: int,
        cap: float,
        books: Books,
        baton: Baton | None = None,
        report: Callable[[Any], None] | None = None,
    ) -> None:
        self.name, self.root, self.rng, self.cap = name, root, rng, cap
        self.baton, self.report = baton, report
        self.books = books
        self.calls = 0
        self.counts: Counter[str] = Counter()
        self.events: list[Any] = []
        self.failures: list[BaseException] = []
        self.finished: list[Finished] = []
        self.inside: dict[str, int] = {}
        self.fenced: set[int] = set()
        self.replaced = False
        self.on_call: Callable[[int], None] = lambda _call: None
        self.on_episode: Callable[[], None] = lambda: None
        self.on_overrun: Callable[[], None] = lambda: None
        self.overrun_at = rng.randint(1, 6) if rng.random() < 0.15 else 0
        self.local = threading.local()
        self.scripts = [self._script() for _ in range(episodes)]
        self.turns: Counter[int] = Counter()
        self.deferrals = 0
        gateway = InferenceGatewayServer(
            InferenceGatewayConfig(upstream_base_url="http://model"), upstream_api_key="unused"
        )
        route = GatewayRoute(gateway, Models(self).client, retry_backoff_s=0.0)
        # A peer fleet on the same gateway. While it holds a slot, ours is really busy.
        self.peer = GatewaySlotPool.for_route(route, run_id="peer")
        workers = Workers(self)
        config = FleetConfig(
            tasks=(FleetTask(PROBLEM, RepoSource(repo_path="mirror/toy"), InProcessGate()),),
            worker_urls=("http://node-1", "http://node-2"),
            llm_factory=lambda index: Models(self).client(index, "unused", {}),
            ledger_root=root / "ledger",
            concurrency=slots,
            episodes=episodes,
            max_budget_usd=cap,
            limits=AgentLimits(max_turns=4, per_run_budget_usd=cap),
            require_worker_token=False,
            run_id=RUN_ID,
            idle_backoff_s=0.0,
            acquire_timeout_s=WAIT_S,
            max_consecutive_errors=100,
            board=FleetBoardConfig(root / "board.sqlite3", KEY, board_scope="shared"),
            gateway=route,
        )
        pool = NodePool(config.worker_urls, client_factory=workers.client)
        before = durable_totals(root)
        self.runner = FleetRunner(config, pool=pool)
        after = durable_totals(root)
        require(before == after, "budget", f"a new runner changed {before} to {after}")
        self._reserve = self.runner.budget.reserve
        vars(self.runner.budget)["reserve"] = self.reserve
        self._run_episode, self._loop = self.runner.run_episode, self.runner._worker_loop
        vars(self.runner).update(run_episode=self.episode, _worker_loop=self.loop)

    def _script(self) -> tuple[str, int]:
        kind = self.rng.choices(
            ("good", "bad", "idle", "vm_down", "witness_down"), (50, 20, 10, 8, 12)
        )[0]
        value = self.rng.randrange(2, 9)
        return kind, {"bad": -value, "witness_down": 10 * value + 9}.get(kind, value)

    # -- called by the endpoints ------------------------------------------

    def handover(self) -> None:
        """Let another slot run. Threads that belong to no slot pass."""
        slot = getattr(self.local, "slot", None)
        if self.baton is not None and slot is not None:
            self.audit()
            self.baton.park(slot)

    def fault(self, kind: str) -> bool:
        index = self.inside.get(getattr(self.local, "slot", ""))
        return index is not None and self.scripts[index][0] == kind

    def reserve(self, amount_usd: float) -> bool:
        """Around the real method, to know when a charge can exist without a request."""
        self._tell("reserving", (amount_usd, Hooks.commits))
        self.books.asked = amount_usd
        admitted = self._reserve(amount_usd)
        if not admitted:
            self._tell("not reserved", None)
            self.books.asked = None
        return admitted

    def start_call(self, ceiling: float) -> int:
        self._tell("start", ceiling)
        require(not self.books.overrun_known, "budget", "a request was sent after an overrun")
        if ONE_RUNNER_PER_RUN:  # Nobody else runs between the reservation and this request.
            require(not self.replaced, "lease", "a replaced runner started a model call")
        self.calls += 1
        call = self.books.start(ceiling, self.cap)
        self.on_call(call)
        return call

    def finish_call(self, call: int, bill: float, *, known: bool) -> None:
        self._tell("finish", (call, bill, known, Hooks.commits))
        # Open when its runner was replaced, or started later. ``settle`` checks the booking.
        self.counts["finished_late"] += self.replaced
        self.books.finish(call, bill, known=known)
        if call in self.books.overruns:
            self.on_overrun()

    def next_message(self, index: int) -> Row:
        kind, value = self.scripts[index]
        turn = self.turns[index]
        self.turns[index] += 1
        if turn == 0 and kind != "idle":
            name, args = "bash", {"cmd": f"echo {value} > value.txt"}
        else:
            name, args = "finish", {"summary": f"try {value} in episode {index}"}
        call = {"name": name, "arguments": json.dumps(args)}
        return {"content": None, "tool_calls": [{"id": f"c{turn}", "function": call}]}

    def trace(self, *event: Any) -> None:
        self.events.append([self.name, *event])
        self._tell("trace", self.events[-1])

    def _tell(self, kind: str, value: Any) -> None:
        if self.report is not None:
            self.report((kind, value))

    # -- around the real runner -------------------------------------------

    def loop(self, slot_index: int) -> None:
        slot = f"{self.name}-{slot_index}"
        self.local.slot = slot
        try:
            if self.baton is not None:
                self.baton.park(slot)
            self._loop(slot_index)
        finally:
            if self.baton is not None:
                self.baton.leave(slot)

    def episode(self, index: int, slot: str) -> Any:
        mine = self.local.slot
        replaced = self.replaced
        held: GatewaySlotLease | None = None
        self.on_episode()
        if self.rng.random() < 0.2:
            held = self.peer.acquire(slot, "peer-episode")
            self.deferrals += 1
        else:
            self.inside[mine] = index
        try:
            outcome = self._run_episode(index, slot)
        finally:
            self.inside.pop(mine, None)
            self.peer.release(held)
        if outcome is None:
            self.trace("deferred" if held else "not started", index)
            return None
        if ONE_RUNNER_PER_RUN:
            require(not replaced, "lease", f"a replaced runner started episode {index}")
        done = Finished(
            index,
            outcome.status,
            outcome.verdict.value if outcome.verdict is not None else None,
            outcome.attempt.attempt_id if outcome.attempt and outcome.receipt else None,
            outcome.promoted,
            index in self.fenced,
        )
        self.finished.append(done)
        self._tell("finished", done)
        self.trace("finished", index, done.status, done.verdict, done.promoted)
        return outcome

    def audit(self, *, final: bool = False) -> None:
        self.books.check(self.cap)
        self.books.check_meter(self.runner.budget, self.cap, final=final)
        one_live_owner(self.root / "board.sqlite3", time.time())

    def run(self) -> None:
        if self.baton is not None:
            self.baton.expect(f"{self.name}-{i}" for i in range(self.runner._config.concurrency))
        frontier = self.runner.frontier_hint(PROBLEM.problem_id)
        assert frontier is not None
        best = best_metric(self.root)
        require(frontier.best_metric == best, "crash", f"{frontier.best_metric} is not {best}")
        try:
            summary = self.runner.run()
        finally:
            if self.failures:
                raise self.failures[0]
        indexes = [f.index for f in self.finished]
        require(len(set(indexes)) == len(indexes), "crash", f"an episode ran twice: {indexes}")
        if summary.stop_reason == "episodes complete":
            require(sorted(indexes) == list(range(len(self.scripts))), "crash", "episode missing")
            require(summary.deferred == self.deferrals, "crash", "wrong number of deferrals")
        if ONE_RUNNER_PER_RUN and not self.replaced:
            reason = summary.stop_reason
            require(not reason.startswith("board unavailable"), "lease", f"locked out: {reason}")
        self.counts["deferred"] += self.deferrals
        self.counts[f"stop: {summary.stop_reason}"] += 1
        self.trace("stopped", summary.stop_reason)

    def settle(self) -> None:
        """The final bill. Call it when every runner that shares the budget has ended."""
        self.audit(final=True)
        self.trace("spent", round(self.runner.budget.spent_usd, 9))


# ---------------------------------------------------------------------------
# Evidence oracle: raw ledger and board rows
# ---------------------------------------------------------------------------


def _records(root: Path, kind: str) -> dict[str, Row]:
    path = root / "ledger" / "ledger.sqlite3"
    if not path.exists() or not query(path, "SELECT 1 FROM sqlite_master WHERE name = 'records'"):
        return {}
    rows = query(path, "SELECT * FROM records")
    return {r["id"]: json.loads(bytes(r["body"])) for r in rows if r["kind"] == kind}


def best_metric(root: Path) -> float:
    receipts = _records(root, "receipts").values()
    return max([BASELINE, *(r["metric_value"] for r in receipts if r["verdict"] == "pass")])


def check_evidence(root: Path, finished: list[Finished], kills: int) -> list[list[Any]]:
    """Every reported result is stored once, with exactly the board posts that belong to it."""
    attempts, receipts = _records(root, "attempts"), _records(root, "receipts")
    batches = query(root / "ledger" / "ledger.sqlite3", "SELECT * FROM batches ORDER BY seq")
    stored = [b["attempt_id"] for b in batches]
    require(len(set(stored)) == len(stored), "crash", "an attempt was published twice")
    require(set(stored) == set(attempts), "crash", "an attempt without its batch")
    listed = {r for b in batches for r in json.loads(b["receipt_ids"])}
    require(listed == set(receipts), "crash", "a receipt without its batch")
    posts: list[Row] = []
    board = root / "board.sqlite3"
    # A process can die before the board has its tables.
    if board.exists() and query(board, "SELECT 1 FROM sqlite_master WHERE name = 'board_meta'"):
        audit_chains(board, KEY.public_key_hex)
        posts = query(board, "SELECT * FROM posts ORDER BY seq")
    seen: Counter[tuple[str, str]] = Counter()
    for post in posts:
        prefix = re.search(r"attempt ([0-9a-f]{16})", post["body"])
        assert prefix is not None, post["body"]
        owner = [a for a in attempts if a.startswith(prefix.group(1))]
        require(len(owner) == 1, "crash", "a post about an attempt that is not in the ledger")
        seen[owner[0], post["channel"]] += 1
    require(all(n == 1 for n in seen.values()), "dedupe", f"posted twice: {seen}")
    for done in finished:
        if done.attempt is None:
            continue
        require(done.attempt in attempts, "crash", f"episode {done.index} lost its attempt")
        got = {channel for attempt, channel in seen if attempt == done.attempt}
        want = {"findings"}
        want |= {"dead-ends"} if done.verdict == "fail" else set()
        want |= {"milestones"} if done.promoted else set()
        if done.fenced:
            require(not got, "lease", f"a replaced owner posted to {sorted(got)}")
        else:
            require(got == want, "crash", f"episode {done.index}: {sorted(got)} not {sorted(want)}")
    known = {done.attempt for done in finished}
    extra = len(set(attempts) - known)
    # A killed process may have published the episode that it could not report any more.
    require(extra <= kills, "crash", f"{extra} attempts nobody reported")
    return [[attempts[b["attempt_id"]]["patch_diff"], json.loads(b["decision"])] for b in batches]


# ---------------------------------------------------------------------------
# Campaigns
# ---------------------------------------------------------------------------


def _cap(rng: random.Random) -> float:
    return rng.choice((0.05, 0.1, 0.2, 1.0))


def fleet_campaign(seed: int, root: Path) -> tuple[list[Any], Counter[str]]:
    """Several slots under one budget. Often a second runner takes the run over halfway."""
    rng = random.Random(f"fleet:{seed}")
    baton = Baton(random.Random(f"baton:{seed}"))
    slots = rng.randint(1, 3)
    size: Row = {"slots": slots, "episodes": rng.randint(3, 6), "cap": _cap(rng), "baton": baton}
    books = Books()
    first = Fleet("a", root, random.Random(f"a:{seed}"), books=books, **size)
    fleets = [first]
    errors: list[BaseException] = []
    threads: list[threading.Thread] = []

    def second() -> None:
        try:
            late = Fleet("b", root, random.Random(f"b:{seed}"), books=books, **size)
            fleets.append(late)
            late.run()
        except BaseException as exc:
            errors.append(exc)
            for i in range(slots):
                baton.leave(f"b-{i}")

    def take_over(call: int) -> None:
        if call == moment:
            # Every slot of the first runner that is inside an episode loses its lease now.
            first.fenced = set(first.inside.values())
            first.replaced = True
            baton.expect(f"b-{i}" for i in range(slots))
            threads.append(threading.Thread(target=second, daemon=True))
            threads[0].start()

    moment = rng.randint(1, 8) if rng.random() < 0.6 else 0
    first.on_call = take_over
    try:
        first.run()
    finally:
        for thread in threads:
            thread.join(WAIT_S)
    if errors:
        raise errors[0]
    assert not any(thread.is_alive() for thread in threads), "the second runner never ended"
    for fleet in fleets:
        fleet.settle()
    counts = sum((f.counts for f in fleets), Counter[str]())
    counts["takeover"] += len(fleets) - 1
    counts["fenced"] += len(first.fenced)
    finished = [f for fleet in fleets for f in fleet.finished]
    decisions = check_evidence(root, finished, 0)
    counts["published"] += len(decisions)
    return [f.events for f in fleets] + [decisions], counts


def _doomed(
    pipe: Any,
    seed: int,
    name: str,
    root: Path,
    size: Row,
    episode: int,
    kill: Plan,
    schedule: str | None,
) -> None:
    """Die at a statement counted from the start of an episode, or of the process if 0.

    With a fixed schedule, die at the reservation commit or either edge of an overrun commit.
    """
    hook_connections()
    Hooks.pipe = pipe

    def report(message: Any) -> None:
        pipe.send(message)
        if schedule == "reservation" and message[0] == "reserving":
            # Kill inside reserve(), after its precharge lands but before the request.
            Hooks.plan = Plan(COMMIT, "after")

    Hooks.plan = kill if episode == 0 else Plan()
    begun = 0

    def on_episode() -> None:
        nonlocal begun
        begun += 1
        if begun == episode:
            Hooks.plan = kill

    def on_overrun() -> None:
        # The first commit after this reply is its settlement.
        if schedule in ("before", "after"):
            Hooks.plan = Plan(COMMIT, schedule)

    try:
        try:
            fleet = Fleet(name, root, random.Random(f"{name}:{seed}"), report=report, **size)
        except FleetBudgetError as exc:
            pipe.send(("refused", str(exc)))
            return
        fleet.on_episode, fleet.on_overrun = on_episode, on_overrun
        fleet.run()
        fleet.settle()
    except Violation as exc:
        pipe.send(("violation", (exc.prop, exc.detail)))
    else:
        pipe.send(("survived", None))


def crash_campaign(
    seed: int, root: Path, *, schedule: str | None = None
) -> tuple[list[Any], Counter[str]]:
    """One or two processes die at a SQL statement of any database. The last one ends normally.

    A process that ends before its statement comes is counted as ``survived``, never as a crash.
    """
    rng = random.Random(f"crash:{seed}")
    counts: Counter[str] = Counter()
    events: list[Any] = []
    finished: list[Finished] = []
    size: Row = {"slots": 1, "episodes": rng.randint(2, 4), "cap": _cap(rng)}
    books = Books()
    deaths = 1 if schedule == "reservation" else rng.randint(1, 2)
    recovered = 0  # Results reported by a process that was then killed.
    orphaned = False  # Killed after its budget file was made and before the ledger knew it.
    for number in range(deaths):
        episode = rng.randint(0, size["episodes"])
        kill = (
            Plan()
            if schedule == "reservation"
            else Plan(rng.randint(1, 45), rng.choice(("before", "after")))
        )
        reported = len(finished)
        asked_at = 0  # Commits before the last reservation.
        replied: tuple[int, int] | None = None  # The last call, and the commits before its reply.
        pipe, child = FORK.Pipe()
        args = (child, seed, f"g{number}", root, size | {"books": books}, episode, kill, schedule)
        process = start(_doomed, args)
        child.close()
        try:
            while True:
                assert pipe.poll(WAIT_S), "a runner is silent"
                message = pipe.recv()
                match message[0]:
                    case "reserving":
                        books.asked, asked_at = message[1]
                    case "not reserved":
                        books.asked = None
                    case "start":
                        replied = None
                        books.start(message[1], size["cap"])
                    case "finish":
                        call, bill, known, commits = message[1]
                        books.finish(call, bill, known=known)
                        replied = call, commits
                    case "killed":
                        events.append([number, "killed"])
                        if message[2] > asked_at:
                            books.killed_in_reservation(size["cap"])
                        books.asked = None
                        # No commit at all since the reply, so its settlement is not committed.
                        if replied is not None and replied[1] == message[2]:
                            books.killed_before_settlement(replied[0])
                        elif replied is not None and replied[0] in books.overruns:
                            counts["killed_after_saved_overrun"] += 1
                    case "finished":
                        finished.append(message[1])
                    case "trace":
                        events.append(message[1])
                    case "refused":
                        fair = orphaned and never_enrolled(root, books)
                        require(fair, "crash", f"refused: {message[1]}")
                    case "violation":
                        raise Violation(*message[1])
                    case other:
                        counts["survived"] += other == "survived"
                        events.append([number, other])
        except EOFError:
            process.join(WAIT_S)  # It closed the pipe, so it is about to end by itself.
        finally:
            stop(process)
            pipe.close()
        announced = events[-1:] == [[number, "killed"]]
        want = -signal.SIGKILL if announced else 0
        assert process.exitcode == want, (process.exitcode, events[-3:])
        counts["killed"] += announced
        # Seen before a successor can touch anything. No other refusal of this run is accepted.
        orphaned |= announced and never_enrolled(root, books)
        books.check_totals(durable_totals(root))
        books.overrun_known = bool(books.overruns)  # Whoever comes next has to stop at once.
        check_evidence_if_any(root, finished, counts["killed"])
        if announced:
            recovered += sum(f.attempt is not None for f in finished[reported:])
    try:
        last = Fleet("last", root, random.Random(f"last:{seed}"), books=books, **size)
    except FleetBudgetError as exc:
        fair = orphaned and never_enrolled(root, books)
        require(fair, "crash", f"the run was refused: {exc}")
        counts["refused_run"] += 1
        return [events, "refused"], counts
    last.run()
    last.settle()
    counts["unsaved_overrun"] += len(books.unsaved)
    counts["saved_overrun"] += len(books.overruns)
    counts["unrequested"] += len(books.unrequested)
    states = query(root / "board.sqlite3", "SELECT * FROM slot_leases WHERE state = 'active'")
    require(not states, "lease", f"{len(states)} leases survived their process")
    decisions = check_evidence(root, finished + last.finished, counts["killed"])
    counts += last.counts
    counts["recovered_results"] += recovered
    return [events, last.events, decisions], counts


def never_enrolled(root: Path, books: Books) -> bool:
    """Died after its budget file was made and before the ledger knew it, so before any call."""
    ledger = root / "ledger" / "ledger.sqlite3"
    files = list(ledger.parent.glob("ledger.sqlite3.fleet-budget-*.sqlite3"))
    if len(files) != 1 or books.ceilings:
        return False
    if any(r["key"].startswith("fleet-budget") for r in query(ledger, "SELECT * FROM meta")):
        return False
    return not any(any(row[1:]) for row in _budget_rows(root))


def check_evidence_if_any(root: Path, finished: list[Finished], kills: int) -> None:
    """Right after a death, before a successor can repair or hide anything."""
    ledger = root / "ledger" / "ledger.sqlite3"
    if ledger.exists() and query(ledger, "SELECT 1 FROM sqlite_master WHERE name = 'batches'"):
        check_evidence(root, finished, kills)
    else:
        require(not finished, "crash", "the ledger is gone")


class BatonLock:
    """A lock whose waiters hand the baton on instead of blocking the only running thread."""

    def __init__(self, wait: Callable[[], None]) -> None:
        self._wait, self._held = wait, False

    def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
        while self._held:
            self._wait()
        self._held = True
        return True

    def release(self) -> None:
        self._held = False

    def __enter__(self) -> None:
        self.acquire()

    def __exit__(self, *_exc: object) -> None:
        self.release()


def meter_campaign(seed: int, root: Path) -> tuple[list[Any], Counter[str]]:
    """Threads share the runner's budget and are switched between any two lines of the meter."""
    baton = Baton(random.Random(f"baton:{seed}"))
    names = [f"m-{i}" for i in range(3)]
    cap = 1.0
    config = FleetConfig(
        tasks=(FleetTask(PROBLEM, RepoSource(repo_path="mirror/toy")),),
        worker_urls=("http://node-1",),
        llm_factory=lambda index: OpenAICompatibleLLMClient(
            "http://model", "m", is_free_route=True
        ),
        ledger_root=root / "ledger",
        max_budget_usd=cap,
        require_worker_token=False,
        run_id=RUN_ID,
    )
    meter = FleetRunner(config).budget
    local = threading.local()
    for name, value in list(vars(meter).items()):
        if isinstance(value, type(threading.Lock())):
            vars(meter)[name] = BatonLock(lambda: baton.park(local.name))
    books = Books()
    trace: list[Any] = []
    counts: Counter[str] = Counter()
    errors: list[BaseException] = []
    methods = {"reserve", "settle", "hold", "release", "_book"}

    def on_line(_frame: FrameType, event: str, _arg: Any) -> Any:
        if event == "line" and local.rng.random() < 0.4:
            baton.park(local.name)
        return on_line

    def on_call(frame: FrameType, _event: str, _arg: Any) -> Any:
        mine = frame.f_code.co_name in methods and frame.f_locals.get("self") is meter
        return on_line if mine else None

    def work(name: str) -> None:
        local.name, local.rng = name, random.Random(f"{name}:{seed}")
        try:
            baton.park(name)
            child = BudgetMeter(cap, parent=meter)
            sys.settrace(on_call)
            for _ in range(6):
                amount = local.rng.choice((0.125, 0.25, 0.5))
                admitted = child.reserve(amount)
                trace.append([name, "reserve", amount, admitted])
                counts["admitted" if admitted else "refused"] += 1
                if not admitted:
                    continue
                call = books.start(amount, cap)
                baton.park(name)
                how = local.rng.choice(("settle", "settle", "hold", "release", "invalid"))
                part = {"settle": amount / 2, "release": 0.0}.get(how, amount)
                # Closed first: between two lines the meter may already show the lower value.
                books.finish(call, part, known=True)
                if how == "hold":
                    child.hold(amount)
                elif how == "release":
                    child.release(amount)
                else:
                    child.settle(amount, float("nan") if how == "invalid" else part)
                counts[how] += 1
                trace.append([name, how, amount])
        except BaseException as exc:
            errors.append(exc)
        finally:
            sys.settrace(None)
            baton.leave(name)

    baton.expect(names)
    threads = [threading.Thread(target=work, args=(name,), daemon=True) for name in names]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(WAIT_S)
    if errors:
        raise errors[0]
    assert not any(thread.is_alive() for thread in threads), "a thread never ended"
    spent, reserved = meter.spent_usd, meter.reserved_usd
    require(reserved == 0, "budget", f"{reserved} still reserved")
    require(spent == books.totals[0], "budget", f"{spent} is not {books.totals[0]}")
    trace.append(["spent", spent])
    return trace, counts


CAMPAIGNS: dict[str, Campaign] = {
    "fleet": fleet_campaign,
    "crash": crash_campaign,
    "reservation": lambda seed, root: crash_campaign(seed, root, schedule="reservation"),
    "unsaved": lambda seed, root: crash_campaign(seed, root, schedule="before"),
    "saved": lambda seed, root: crash_campaign(seed, root, schedule="after"),
    "meter": meter_campaign,
}

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:], CAMPAIGNS))
