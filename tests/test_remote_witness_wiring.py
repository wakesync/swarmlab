"""verify_with_remote_witness driven by the replay reducer, against scripted daemons.

Each case fixes the requests in order, the reducer events and the receipt. Replies carry
real Ed25519 signatures; only the wire, the clock and the static gate are scripted.
"""

from __future__ import annotations

import hashlib
import json
import shlex
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, tzinfo
from functools import lru_cache
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import patch

import pytest

from swarmlab.adapters.flashprove2 import build_fp2_problem
from swarmlab.contracts import Attempt, EvidenceLevel, ProblemSpec, VerificationReceipt
from swarmlab.contracts.fp2 import FP2_INDEX
from swarmlab.contracts.models import verify_receipt_signature
from swarmlab.core.remote_witness import Replay, advance
from swarmlab.harness import host_identity
from swarmlab.harness import live_agent as live
from test_fp2_packs import attempt as fp2_attempt
from test_fp2_packs import real_output_text
from test_signed_receipts import _attempt, _problem
from witness_signing import ACCEPT_LINE, FLAG, REJECT_LINE, WITNESS_KEY, sign_reply

type Result = tuple[VerificationReceipt, live.WitnessTrace]
type Verify = Callable[..., Result]
KEY = WITNESS_KEY.public_key_hex


@dataclass(frozen=True)
class Reply:
    """One scripted answer. ``edit`` happens before signing, ``tamper`` after it."""

    edit: dict[str, object] = field(default_factory=dict[str, object])
    tamper: dict[str, object] = field(default_factory=dict[str, object])
    signed: bool | None = None
    error: Exception | None = None
    after_s: float = 0.0
    cancel: bool = False
    # Another replay records this nonce before the reply is checked.
    seen: bool = False


@dataclass(frozen=True)
class Host:
    replies: tuple[Reply, ...] = ()
    health: Reply = Reply()
    name: str | None = None
    signed: bool = True
    accepted: bool = True
    # Time between the return of a health call and the next line of the caller.
    stall_s: float = 0.0


@dataclass(frozen=True)
class Case:
    events: str
    calls: str
    hosts: tuple[Host, ...] = (Host(),)
    want: str = "error UNTESTED"
    reason: str | None = None
    failed: bool = False
    transport: bool = False
    hostile: int = 2
    kind: str = "exit_code"
    retry: bool = True
    options: dict[str, object] = field(default_factory=dict[str, object])
    bound: dict[str, object] = field(default_factory=dict[str, object])
    # The local host name is not cached yet, and looking it up fails or takes a cancel.
    lookup_error: Exception | None = None
    lookup_cancels: bool = False
    # Cancel at this clock reading, which is between a failed request and its failover.
    cancel_at_reading: int = 0


@dataclass
class World:
    """Clock, cancellation and request log shared by the daemons of one run."""

    now: float = 1000.0
    cancelled: bool = False
    serial: int = 0
    log: list[str] = field(default_factory=list[str])
    events: list[str] = field(default_factory=list[str])
    seen: set[str] = field(default_factory=set[str])
    readings: int = 0
    cancel_at_reading: int = 0
    # Requests already sent at each lookup of the local host name.
    lookups: list[int] = field(default_factory=list[int])

    def clock(self) -> float:
        self.readings += 1
        self.cancelled |= self.readings == self.cancel_at_reading
        return self.now

    def token(self, size: int) -> str:
        self.serial += 1
        return f"{self.serial:0{2 * size}x}"

    def play(self, reply: Reply) -> None:
        self.now += reply.after_s
        self.cancelled |= reply.cancel
        if reply.error is not None:
            raise reply.error


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


class Daemon:
    def __init__(self, world: World, name: str, host: Host, stdout: str, mirror: str | None):
        self.world, self.name, self.host = world, name, host
        self.stdout, self.mirror = stdout, mirror
        self.node = host.name or f"host-{name}"
        self.script = list(host.replies)
        self.runs = 0

    def health(self) -> live.WorkerHealth:
        self.world.log.append(f"{self.name}.health")
        self.world.play(self.host.health)
        fields: dict[str, Any] = {"jailed_verify": True, **self.host.health.edit}
        key = KEY if self.host.signed else None
        fields.setdefault("witness_pubkey_hex", key)
        ok = bool(fields.pop("ok", True))
        return live.WorkerHealth(ok, self.node, self.name * 8, 4, 512, 512, 0, 4, (), **fields)

    def verify(
        self, source: object, base: str, diff: str, cmd: str, **limits: object
    ) -> live.RemoteVerifyResult:
        params = live._VERIFY_CONTEXT.get()
        assert params is not None
        hostile = params.hostile_parent_nonce is not None
        self.world.log.append(f"{self.name}.{'hostile' if hostile else 'primary'}")
        reply = self.script.pop(0) if self.script else Reply()
        self.world.play(reply)
        if reply.seen:
            self.world.seen.add(params.request_nonce)
        self.runs += 1
        run: dict[str, object] = {
            "run_id": f"{self.name}-{self.runs}",
            "node": self.node,
            "exit_code": 42 if hostile else 0,
            "stdout": REJECT_LINE if hostile else self.stdout,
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
        envelope: dict[str, Any] = {
            "node": self.node,
            "daemon_id": self.name * 8,
            "environment_digest": "e" * 64,
            "base_sha": base,
            "patch_sha256": _sha(diff),
            "verify_cmd_sha256": _sha(cmd),
            "runner_receipt": run,
            "security_acceptance": self.host.accepted,
        }
        if self.mirror is not None:
            envelope["mirror_tree_sha256"] = self.mirror
        request = {"verify_cmd": cmd} | {
            name: getattr(params, name)
            for name in (
                "request_nonce",
                "problem_id",
                "metric_key",
                "parse_mode",
                "hostile_set_sha256",
                "hostile_parent_nonce",
            )
        }
        for name, value in reply.edit.items():
            target = run if name in run else request if name in request else envelope
            target[name] = value
        if self.host.signed if reply.signed is None else reply.signed:
            sign_reply(request, envelope)
        envelope.update(reply.tamper)
        return live.parse_verify_envelope(envelope)


@dataclass(frozen=True)
class Gate:
    """Static admission comes before the reducer, so its answer is an input here."""

    hostile_commands: tuple[str, ...]
    vacuous: str | None = None
    admits: bool = True

    def inspect(self, problem: ProblemSpec, patch_diff: str) -> live.GateDecision:
        return live.GateDecision(self.admits, reason=None if self.admits else "static")

    def check_verifier_output(self, stdout: str) -> str | None:
        return self.vacuous


@dataclass(frozen=True)
class Outcome:
    world: World
    reservation: live.WitnessReservation
    result: Result | None
    raised: Exception | None


def _now(tz: tzinfo) -> datetime:
    return datetime(2027, 1, 1, tzinfo=tz)


# One attempt per kind: its identity includes the time it was made.
@lru_cache
def _fixture(kind: str) -> tuple[ProblemSpec, Attempt, str, str | None]:
    if kind == "fp2":
        problem = build_fp2_problem(FP2_INDEX)
        return problem, fp2_attempt(problem, "diff"), real_output_text(FP2_INDEX), problem.tags[-1]
    problem = _problem()
    if kind == "json":
        verifier = problem.verifier.model_copy(update={"parse_mode": "json_stdout"})
        problem = problem.model_copy(update={"verifier": verifier})
    return problem, _attempt(problem), json.dumps({"score": 1.5}) if kind == "json" else "", None


def run(
    case: Case,
    step: Callable[[Replay, str], Replay] = advance,
    load: Callable[[], Verify] = lambda: live.verify_with_remote_witness,
) -> Outcome:
    world = World(cancel_at_reading=case.cancel_at_reading)
    problem, attempt, stdout, mirror = _fixture(case.kind)
    daemons = [
        Daemon(world, name, host, stdout, mirror)
        for name, host in zip("abcdefgh", case.hosts, strict=False)
    ]
    reservation = live.WitnessReservation(**cast(dict[str, Any], case.bound))
    spares = iter(daemons[1:])

    def retry(deadline: float) -> live.RemoteWorkerClient:
        world.log.append("retry")
        spare = next(spares, None)
        if spare is None:
            raise live.WorkerError("no alternate witness available")
        return cast(live.RemoteWorkerClient, spare)

    if case.retry:
        reservation.retry = retry

    def lookup() -> str:
        world.lookups.append(len(world.log))
        world.cancelled |= case.lookup_cancels
        if case.lookup_error is not None:
            raise case.lookup_error
        return "coordinator"

    wire = live.witness_rpc

    def rpc(
        stop: Callable[[], bool] | None, call: Callable[..., Any], *args: Any, **kw: Any
    ) -> Any:
        reply = wire(stop, call, *args, **kw)
        world.now += sum(d.host.stall_s for d in daemons if call == d.health)
        return reply

    def record(state: Replay, event: str) -> Replay:
        world.events.append(event)
        return step(state, event)

    options: dict[str, Any] = {"session_daemon_id": "work", "session_host": "work-host"}
    options |= {
        "session_base_sha": problem.base_sha,
        "shape": live.VMShape(vcpus=1, mem_mib=256),
    }
    options |= case.options
    gate = Gate(
        tuple(shlex.join((f"check{i}", FLAG)) for i in range(case.hostile)),
        options.pop("vacuous", None),
        options.pop("admits", True),
    )
    result: Result | None = None
    raised: Exception | None = None
    with (
        patch.object(live, "time", SimpleNamespace(monotonic=world.clock)),
        patch.object(live, "datetime", SimpleNamespace(now=_now)),
        patch.object(live, "secrets", SimpleNamespace(token_hex=world.token)),
        patch.object(live, "advance", record),
        patch.object(live, "witness_rpc", rpc),
        patch.object(host_identity, "socket", SimpleNamespace(gethostname=lookup, getfqdn=lookup)),
    ):
        host_identity._own_names.cache_clear()
        try:
            result = load()(
                problem,
                attempt,
                gate=gate,
                witness=daemons[0],
                source=live.RepoSource(repo_url="https://example.invalid/r.git"),
                reservation=reservation,
                seen_nonces=world.seen,
                cancelled=lambda: world.cancelled,
                **options,
            )
        except Exception as exc:
            raised = exc
        finally:
            host_identity._own_names.cache_clear()
    return Outcome(world, reservation, result, raised)


def busy(status: int | None = 503, **kw: Any) -> Reply:
    return Reply(error=live.WorkerError("busy", status), **kw)


DOWN = Host(health=busy())
LATE = Host((busy(),))
PASS_2 = "a.health a.primary a.hostile a.hostile"
ORACLE = "pass VERIFIED_ORACLE accepted signed"
SAME: dict[str, object] = {"allow_same_node_witness": True}
SHARED: dict[str, object] = {"allow_same_host_witness": True}
WEAK = Reply({"security_acceptance": False})
CASES: dict[str, Case] = {
    "static-gate": Case("", "", want="rejected_hostile UNTESTED", options={"admits": False}),
    "session-base": Case("", "", options={"session_base_sha": "f" * 40}, reason="pinned base"),
    "session-daemon-unknown": Case("", "", options={"session_daemon_id": None}),
    "pinned-vcpus": Case(
        "changed",
        "a.health",
        (Host(health=Reply({"verify_pins": True})),),
        reason="requires vcpus=1",
        options={"shape": live.VMShape(vcpus=2, mem_mib=256)},
    ),
    "oracle": Case("ready ok ok ok trusted", PASS_2, want=ORACLE),
    "no-mutants": Case(
        "ready ok trusted", "a.health a.primary", want="pass LIMITED accepted signed", hostile=0
    ),
    "one-mutant": Case("ready ok ok trusted", PASS_2[:-10], want=ORACLE, hostile=1),
    "five-mutants": Case(
        "ready ok ok ok ok ok ok trusted", PASS_2 + " a.hostile" * 3, want=ORACLE, hostile=5
    ),
    "third-failover": Case(
        "busy ready busy busy ready ok ok ok trusted",
        "a.health retry b.health b.primary retry c.health retry "
        "d.health d.primary d.hostile d.hostile",
        (DOWN, LATE, DOWN, Host()),
        ORACLE,
    ),
    "fourth-failover": Case(
        "busy " * 4 + "ready ok ok ok trusted",
        "a.health retry b.health retry c.health retry d.health retry "
        "e.health e.primary e.hostile e.hostile",
        (DOWN, DOWN, DOWN, DOWN, Host()),
        ORACLE,
    ),
    "no-spare-left": Case(
        "busy transport",
        "a.health retry",
        (DOWN,),
        reason="witness transport error",
        failed=True,
        transport=True,
    ),
    "capped-then-independent": Case(
        "ready busy ready ok ok ok trusted",
        "a.health a.primary retry b.health b.primary b.hostile b.hostile",
        (Host((busy(),), name="work-host"), Host()),
        ORACLE,
        options=SHARED,
    ),
    "independent-then-capped": Case(
        "ready busy ready ok ok ok trusted",
        "a.health a.primary retry b.health b.primary b.hostile b.hostile",
        (LATE, Host(name="work-host")),
        "pass LIMITED",
        options=SHARED,
    ),
    "same-node": Case("debug ok ok ok trusted", PASS_2, want="pass LIMITED", options=SAME),
    "same-host": Case(
        "ready ok ok ok trusted",
        PASS_2,
        (Host(name="work-host"),),
        "pass LIMITED",
        options=SHARED,
    ),
    "same-host-unsigned": Case(
        "ready unsigned ok ok trusted",
        PASS_2,
        (Host(name="work-host", signed=False),),
        "pass LIMITED",
        options=SHARED,
    ),
    "same-host-reused-run": Case(
        "ready ok ok ok tampered",
        PASS_2,
        (Host((Reply(), Reply({"run_id": "a-1"})), name="work-host"),),
        reason="invalid signed hostile proof",
        options=SHARED,
    ),
    "cold-lookup-oserror": Case(
        "ready transport",
        "a.health a.primary",
        (LATE,),
        reason="witness transport error",
        failed=True,
        transport=True,
        retry=False,
        options=SHARED,
        lookup_error=OSError("resolver"),
    ),
    "cold-lookup-unicode-error": Case(
        "ready transport",
        "a.health a.primary",
        (LATE,),
        reason="witness transport error",
        failed=True,
        transport=True,
        retry=False,
        options=SHARED,
        lookup_error=UnicodeError("label too long"),
    ),
    "cold-lookup-cancelled": Case(
        "ready ok ok ok trusted", PASS_2, want=ORACLE, options=SHARED, lookup_cancels=True
    ),
    "cold-lookup-fails-after-exchange": Case(
        "ready ok ok ok",
        PASS_2,
        want="OSError",
        options=SHARED,
        lookup_error=OSError("resolver"),
    ),
    "expired-after-spare-health": Case(
        "busy expired",
        "a.health retry b.health",
        (DOWN, Host(stall_s=31)),
        reason="witness attestation rejected: replay deadline exceeded",
    ),
    "expired-in-spare-health": Case(
        "busy expired",
        "a.health retry b.health",
        (DOWN, Host(health=Reply(after_s=31))),
        reason="replay deadline exceeded",
    ),
    "late-in-primary": Case(
        "ready lateBusy",
        "a.health a.primary",
        (Host((busy(after_s=31),)), Host()),
        reason="witness transport error",
        failed=True,
        transport=True,
    ),
    "late-in-health": Case(
        "transport",
        "a.health",
        (Host(health=busy(after_s=31)), Host()),
        reason="witness transport error",
        failed=True,
        transport=True,
    ),
    "health-no-retry": Case(
        "transport", "a.health", (DOWN,), failed=True, transport=True, retry=False
    ),
    "health-status": Case(
        "transport", "a.health", (Host(health=busy(500)), Host()), failed=True, transport=True
    ),
    "health-protocol": Case(
        "transport",
        "a.health",
        (Host(health=Reply(error=live.WorkerProtocolError("bad"))), Host()),
        failed=True,
        transport=True,
    ),
    "health-unhealthy": Case(
        "busy ready ok ok ok trusted",
        "a.health retry b.health b.primary b.hostile b.hostile",
        (Host(health=Reply({"ok": False})), Host()),
        ORACLE,
    ),
    "health-value-error": Case(
        "failed",
        "a.health",
        (Host(health=Reply(error=ValueError("bad"))), Host()),
        reason="replay error: ValueError",
    ),
    "health-recursion": Case(
        "failed",
        "a.health",
        (Host(health=Reply(error=RecursionError())), Host()),
        reason="replay error: RecursionError",
    ),
    "changed-host": Case(
        "changed", "a.health", bound={"host": "other"}, reason="hostname changed", failed=True
    ),
    "changed-daemon": Case(
        "changed", "a.health", bound={"daemon_id": "x"}, reason="daemon changed", failed=True
    ),
    "changed-key": Case(
        "changed", "a.health", bound={"pubkey_hex": "0" * 64}, reason="key changed", failed=True
    ),
    "lost-jail": Case(
        "changed",
        "a.health",
        (Host(health=Reply({"jailed_verify": False})),),
        bound={"require_jailed": True},
        reason="lost jailed verification",
        failed=True,
    ),
    "work-daemon": Case(
        "changed",
        "a.health",
        options={"session_daemon_id": "a" * 8},
        reason="is the work session daemon",
    ),
    "work-host": Case(
        "changed", "a.health", (Host(name="work-host"),), reason="matches work session host"
    ),
    "cancel-health": Case(
        "cancel", "a.health", (Host(health=Reply(cancel=True)),), "ReplayDeferred"
    ),
    "cancel-before-failover": Case(
        "cancel", "a.health", (DOWN, Host()), "ReplayDeferred", cancel_at_reading=2
    ),
    "cancel-before-failover-from-primary": Case(
        "ready cancel", "a.health a.primary", (LATE, Host()), "ReplayDeferred", cancel_at_reading=2
    ),
    "cancel-spare-health": Case(
        "busy cancel",
        "a.health retry b.health",
        (DOWN, Host(health=Reply(cancel=True))),
        "ReplayDeferred",
    ),
    "cancel-primary": Case(
        "ready cancel", "a.health a.primary", (Host((Reply(cancel=True),)),), "ReplayDeferred"
    ),
    "cancel-hostile": Case(
        "ready ok cancel",
        "a.health a.primary a.hostile",
        (Host((Reply(), Reply(cancel=True))),),
        "ReplayDeferred",
    ),
    "primary-status": Case(
        "ready transport",
        "a.health a.primary",
        (Host((busy(400),)), Host()),
        failed=True,
        transport=True,
    ),
    "primary-value-error": Case(
        "ready failed",
        "a.health a.primary",
        (Host((Reply(error=ValueError("bad")),)),),
        reason="replay error: ValueError",
    ),
    "primary-fail": Case(
        "ready failed",
        "a.health a.primary",
        (Host((Reply({"exit_code": 1}),)),),
        "fail UNTESTED accepted signed",
        "verifier exited nonzero",
    ),
    "primary-fail-weak": Case(
        "ready failed",
        "a.health a.primary",
        (Host((Reply({"exit_code": 1, "security_acceptance": False}),)),),
        "fail UNTESTED signed",
    ),
    "primary-timeout": Case(
        "ready failed",
        "a.health a.primary",
        (Host((Reply({"exit_code": 124, "timed_out": True}),)),),
        "timeout UNTESTED accepted signed",
    ),
    "primary-vacuous": Case(
        "ready failed",
        "a.health a.primary",
        want="rejected_vacuous UNTESTED accepted",
        options={"vacuous": "no targets"},
        reason="anti-vacuity: no targets",
    ),
    "primary-base": Case(
        "ready identity",
        "a.health a.primary",
        (Host((Reply(tamper={"base_sha": "b" * 40}),)),),
        reason="base_sha does not match",
        failed=True,
    ),
    "primary-signature": Case(
        "ready signature",
        "a.health a.primary",
        (Host((Reply(tamper={"signature_hex": "0" * 128}),)),),
        reason="receipt signature invalid",
        failed=True,
    ),
    "primary-replayed-nonce": Case(
        "ready replay",
        "a.health a.primary",
        (Host((Reply(seen=True),)),),
        reason="request_nonce replayed",
        failed=True,
    ),
    "hostile-replayed-nonce": Case(
        "ready ok replay",
        "a.health a.primary a.hostile",
        (Host((Reply(), Reply(seen=True))),),
        reason="hostile mutant #0: witness request_nonce replayed",
        failed=True,
    ),
    "json-metric": Case("ready ok ok ok trusted", PASS_2, want=ORACLE, kind="json"),
    "json-no-metric": Case(
        "ready failed",
        "a.health a.primary",
        (Host((Reply({"stdout": '{"other": 1}'}),), signed=False),),
        want="error UNTESTED accepted",
        reason="replay error: ValueError",
        kind="json",
    ),
    "json-malformed": Case(
        "ready failed",
        "a.health a.primary",
        (Host((Reply({"stdout": "{"}),), signed=False),),
        want="error UNTESTED accepted",
        reason="replay error: JSONDecodeError",
        kind="json",
    ),
    "fp2": Case("ready ok ok ok trusted", PASS_2, want=ORACLE, kind="fp2"),
    "fp2-mirror-primary": Case(
        "ready mirror",
        "a.health a.primary",
        (Host((Reply({"mirror_tree_sha256": "0" * 64}),)),),
        reason="FP2 mirror mismatch",
        failed=True,
        kind="fp2",
    ),
    "fp2-mirror-hostile": Case(
        "ready ok mirror",
        "a.health a.primary a.hostile",
        (Host((Reply(), Reply({"mirror_tree_sha256": "0" * 64}))),),
        reason="hostile mutant #0: FP2 mirror mismatch",
        failed=True,
        kind="fp2",
    ),
    "fp2-invalid-output": Case(
        "ready failed",
        "a.health a.primary",
        (Host((Reply({"stdout": "{}"}),)),),
        "rejected_vacuous UNTESTED accepted signed",
        kind="fp2",
    ),
    "hostile-environment": Case(
        "ready ok ok identity",
        PASS_2,
        (Host((Reply(), Reply(), Reply({"environment_digest": "f" * 64}))),),
        reason="hostile mutant #1: witness environment changed",
        failed=True,
    ),
    "hostile-signs-alone": Case(
        "ready unsigned signature",
        "a.health a.primary a.hostile",
        (Host((Reply(), Reply(signed=True)), signed=False),),
        reason="inconsistent signing",
        failed=True,
    ),
    "hostile-stops-signing": Case(
        "ready ok identity",
        "a.health a.primary a.hostile",
        (Host((Reply(), Reply(signed=False))),),
        reason="request_nonce missing",
        failed=True,
    ),
    "hostile-other-parent-signed": Case(
        "ready ok signature",
        "a.health a.primary a.hostile",
        (Host((Reply(), Reply({"hostile_parent_nonce": "f" * 32}))),),
        reason="signature invalid",
        failed=True,
    ),
    "hostile-transport": Case(
        "ready ok transport",
        "a.health a.primary a.hostile",
        (Host((Reply(), busy())), Host()),
        failed=True,
        transport=True,
    ),
    "hostile-value-error": Case(
        "ready ok inconclusive",
        "a.health a.primary a.hostile",
        (Host((Reply(), Reply(error=ValueError("bad")))),),
        "error UNTESTED accepted",
        "replay error: ValueError",
    ),
    "hostile-accepted": Case(
        "ready ok ok accepted",
        PASS_2,
        (Host((Reply(), Reply(), Reply({"exit_code": 0, "stdout": ACCEPT_LINE}))),),
        "rejected_vacuous UNTESTED accepted",
        "hostile mutant #1 was accepted",
    ),
    "hostile-inconclusive": Case(
        "ready ok inconclusive",
        "a.health a.primary a.hostile",
        (Host((Reply(), Reply({"exit_code": 1}))),),
        "error UNTESTED accepted",
        "inconclusive (exit 1)",
    ),
    "hostile-weaker": Case(
        "ready ok weak",
        "a.health a.primary a.hostile",
        (Host((Reply(), WEAK)),),
        reason="without the primary run's security acceptance",
    ),
    "all-weak": Case(
        "ready weak weak weak trusted", PASS_2, (Host(accepted=False),), "pass LIMITED signed"
    ),
    "unsigned": Case(
        "ready unsigned ok ok trusted", PASS_2, (Host(signed=False),), "pass LIMITED accepted"
    ),
    "unsigned-weak": Case(
        "ready weak weak weak trusted",
        PASS_2,
        (Host(signed=False, accepted=False),),
        "pass LIMITED",
    ),
    "weak-primary-signed": Case(
        "ready weak ok ok tampered",
        PASS_2,
        (Host((WEAK,)),),
        reason="differ in security acceptance",
    ),
    "weak-primary-unsigned": Case(
        "ready weak ok ok trusted", PASS_2, (Host((WEAK,), signed=False),), "pass LIMITED"
    ),
    "reused-run": Case(
        "ready ok ok ok tampered",
        PASS_2,
        (Host((Reply(), Reply({"run_id": "a-1"}))),),
        "error UNTESTED accepted",
        "invalid signed hostile proof",
    ),
}


def summary(receipt: VerificationReceipt) -> str:
    words = [receipt.verdict.value, receipt.evidence_level.name]
    words += ["accepted"] * receipt.security_acceptance
    return " ".join(words + ["signed"] * (receipt.signature_hex is not None))


@pytest.mark.parametrize("name", CASES)
def test_events_requests_and_receipt(name: str) -> None:
    case = CASES[name]
    out = run(case)
    assert " ".join(out.world.log) == case.calls
    assert " ".join(out.world.events) == case.events.strip()
    assert out.reservation.failed is case.failed
    if case.options == SHARED:
        # The override compares hosts only once no further request can follow.
        assert set(out.world.lookups) <= {len(out.world.log)}
    if out.result is None:
        assert type(out.raised).__name__ == case.want
        return
    receipt, trace = out.result
    assert summary(receipt) == case.want
    assert live.is_eligible_receipt(
        receipt, EvidenceLevel.VERIFIED_ORACLE, trusted_witness_pubkeys=(KEY,), require_signed=True
    ) is (case.want == ORACLE)
    assert case.reason is None or case.reason in (receipt.failure_reason or "")
    assert (trace.transport_error is not None) is case.transport
    assert trace.hostile_runs == case.calls.count("hostile")
    if receipt.signature_hex is not None:
        assert verify_receipt_signature(receipt, trusted_pubkeys=(KEY,))


# A defect in the host is simulated by changing what one step tells the reducer. The
# replies stay those of a full PASS, so without the reducer each run would publish it.
# Then the exact ending, which is an error receipt, a cap, or no receipt at all, and
# every request sent: a replay that has ended sends nothing more.
ILLEGAL: dict[str, tuple[int, str, str, str]] = {
    "changed witness": (0, "changed", "error UNTESTED", "a.health"),
    "retry before the primary": (0, "busy", "error UNTESTED", "a.health"),
    "hostile reply before the primary": (0, "ok", "error UNTESTED", "a.health"),
    "hostile reply after the last one": (4, "ok", "ValueError", PASS_2),
    "retry after the primary verdict": (2, "busy", "error UNTESTED", PASS_2[:-10]),
    "deadline passed": (1, "lateBusy", "error UNTESTED", "a.health a.primary"),
    "replayed nonce": (2, "replay", "error UNTESTED", PASS_2[:-10]),
    "wrong parent": (2, "wrongParent", "error UNTESTED", PASS_2[:-10]),
    "accepted mutant counted": (3, "accepted", "error UNTESTED", PASS_2),
    "oracle level without signature": (1, "unsigned", "pass LIMITED", PASS_2),
    "oracle level without independence": (0, "debug", "pass LIMITED", PASS_2),
    "oracle level without jail": (1, "weak", "pass LIMITED", PASS_2),
    "eligible after a tampered draft": (4, "tampered", "RuntimeError", PASS_2),
}


def substitute(index: int, event: str) -> Callable[[Replay, str], Replay]:
    """The real reducer, except that step ``index`` reports ``event``."""
    planned = iter(range(index + 1))

    def defect(state: Replay, expected: str) -> Replay:
        return advance(state, event if next(planned, None) == index else expected)

    return defect


@pytest.mark.parametrize("name", ILLEGAL)
def test_reducer_blocks_illegal_transition(name: str) -> None:
    index, event, ending, calls = ILLEGAL[name]
    out = run(CASES["oracle"], substitute(index, event))
    assert " ".join(out.world.log) == calls
    if out.result is None:
        assert type(out.raised).__name__ == ending
        return
    receipt, _ = out.result
    assert summary(receipt).startswith(ending)
    assert not live.is_eligible_receipt(
        receipt, EvidenceLevel.VERIFIED_ORACLE, trusted_witness_pubkeys=(KEY,), require_signed=True
    )
    if ending.startswith("error"):
        assert receipt.signature_hex is None and receipt.metric_value is None


@pytest.mark.parametrize(
    ("first", "index", "calls"), [(DOWN, 0, "a.health"), (LATE, 1, "a.health a.primary")]
)
def test_refused_failover_keeps_the_reservation(first: Host, index: int, calls: str) -> None:
    bound: dict[str, object] = {"host": "host-a", "daemon_id": "a" * 8, "pubkey_hex": KEY}
    out = run(Case("", "", (first, Host()), bound=bound), substitute(index, "transport"))
    assert " ".join(out.world.log) == calls
    held = out.reservation
    assert (held.host, held.daemon_id, held.pubkey_hex) == ("host-a", "a" * 8, KEY)
    assert held.failed and out.result is not None
    assert summary(out.result[0]) == "error UNTESTED"
    assert out.result[1].transport_error == "busy"


def test_unsigned_replies_do_not_bind_the_parent_and_stay_limited() -> None:
    """Known gap: only a signature binds parent nonce and hostile set."""
    other = Reply({"hostile_parent_nonce": "f" * 32, "hostile_set_sha256": "f" * 64})
    case = Case("", "", (Host((Reply(), other, other), signed=False),))
    out = run(case)
    assert out.result is not None
    assert summary(out.result[0]) == "pass LIMITED accepted"
