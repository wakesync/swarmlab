"""RLVREnvServer forwards the operator's Witness pins and one nonce registry to every score."""

from __future__ import annotations

import copy
import json
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, cast

import pytest

from swarmlab.cluster import ed25519
from swarmlab.cluster.fleet_runner import FleetTask, NodePool
from swarmlab.cluster.live_gate import PatchGuardGate
from swarmlab.contracts import EvidenceLevel, ProblemSpec
from swarmlab.harness import live_agent as live
from swarmlab.harness.live_agent import RepoSource, WorkerProtocolError
from swarmlab.rlvr import (
    RLVREnvClient,
    RLVREnvError,
    RLVREnvServer,
    env_server,
    verifiers_rollout_adapter,
)
from swarmlab.sandbox.anti_vacuity import AntiVacuityConfig
from test_live_agent_and_rlvr import FakeWorker
from test_live_agent_and_rlvr import problem as problem
from test_live_agent_and_rlvr import repo as repo
from test_live_agent_and_rlvr import workers as workers
from witness_signing import REJECT, WITNESS_KEY, sign_reply

PIN = WITNESS_KEY.public_key_hex
OTHER_KEY = ed25519.keypair_from_seed(b"\x09" * 32)
OTHER = OTHER_KEY.public_key_hex
NONCE = "ab" * 16

type Reply = Callable[[dict[str, Any], dict[str, Any]], None]


def make_server(
    root: Path,
    problem: ProblemSpec,
    workers: list[FakeWorker],
    *,
    hostile: bool = False,
    witness_host: str | None = None,
    **kwargs: Any,
) -> RLVREnvServer:
    gate = PatchGuardGate(AntiVacuityConfig(hostile_commands=(REJECT,) if hostile else ()))
    return RLVREnvServer(
        {"toy": FleetTask(problem, RepoSource.from_problem(problem), gate=gate)},
        NodePool([w.url for w in workers] or ["http://a"], witness_host=witness_host),
        root / "ledger",
        port=0,
        **kwargs,
    )


def ready(server: RLVREnvServer, value: int = 5) -> str:
    env_id = cast(str, server.reset("toy")["env_id"])
    args = {"path": "value.txt", "content": f"{value}\n"}
    server.step(env_id, {"tool": "write_file", "args": args})
    return env_id


def sign_all(workers: list[FakeWorker], on_verify: Reply | None = None) -> None:
    for worker in workers:
        worker.signed = True
        worker.on_verify = on_verify


def refused(scored: dict[str, object]) -> bool:
    return (
        scored["verdict"] == "error"
        and scored["reward"] is None
        and scored["trainable"] is False
        and scored["security_acceptance"] is False
    )


# -- configuration -------------------------------------------------------------


@pytest.mark.parametrize(
    ("kwargs", "reason"),
    [
        ({"require_signed_witness": True}, "needs pinned"),
        ({"require_signed_witness": True, "trusted_witness_pubkeys": ()}, "not be empty"),
        ({"trusted_witness_pubkeys": ()}, "not be empty"),
        ({"trusted_witness_pubkeys": {}}, "not be empty"),
        ({"trusted_witness_pubkeys": iter(())}, "not be empty"),
        ({"trusted_witness_pubkeys": (key for key in ())}, "not be empty"),
        ({"evidence_floor": EvidenceLevel.VERIFIED_ORACLE}, "needs pinned"),
        (
            {"evidence_floor": EvidenceLevel.VERIFIED_ORACLE, "require_signed_witness": False},
            "needs pinned",
        ),
        ({"trusted_witness_pubkeys": ("",)}, "64-hex"),
        ({"trusted_witness_pubkeys": PIN}, "64-hex"),
        ({"trusted_witness_pubkeys": (PIN, PIN[:-1])}, "64-hex"),
        ({"trusted_witness_pubkeys": (PIN[:-1] + "g",)}, "64-hex"),
        ({"trusted_witness_pubkeys": (bytes.fromhex(PIN),)}, "64-hex"),
        ({"trusted_witness_pubkeys": {"host": None}}, "64-hex"),
        ({"trusted_witness_pubkeys": {" ": PIN}}, "malformed witness host"),
        ({"trusted_witness_pubkeys": {"a b": PIN}}, "malformed witness host"),
        ({"trusted_witness_pubkeys": {"http://a": PIN}}, "malformed witness host"),
        ({"trusted_witness_pubkeys": {7: PIN}}, "malformed witness host"),
        ({"trusted_witness_pubkeys": {"Host.": PIN, "host": OTHER}}, "twice"),
        ({"trusted_witness_pubkeys": {"127.0.0.1": PIN, "::ffff:127.0.0.1": PIN}}, "twice"),
    ],
)
def test_bad_trust_config_is_refused_before_the_port_is_bound(
    tmp_path: Path,
    problem: ProblemSpec,
    monkeypatch: pytest.MonkeyPatch,
    kwargs: dict[str, Any],
    reason: str,
) -> None:
    def bind(*args: object, **kw: object) -> None:
        raise AssertionError("bound a port with an invalid trust config")

    monkeypatch.setattr(env_server, "BoundedThreadingHTTPServer", bind)
    with pytest.raises(ValueError, match=reason):
        make_server(tmp_path, problem, [], **kwargs)


@pytest.mark.parametrize("mapped", [True, False])
def test_caller_cannot_change_the_pins_after_construction(
    tmp_path: Path, problem: ProblemSpec, workers: list[FakeWorker], mapped: bool
) -> None:
    by_host = {w.node.upper(): f" {PIN.upper()} " for w in workers}
    keys = [PIN]
    sign_all(workers)
    pins: object = by_host if mapped else keys
    with make_server(tmp_path, problem, workers, trusted_witness_pubkeys=pins) as server:
        by_host.update({w.node.upper(): OTHER for w in workers})
        keys[:] = [OTHER]
        frozen = server._trusted_witness_pubkeys
        with pytest.raises(TypeError):
            cast(Any, frozen)[workers[0].node if mapped else 0] = OTHER
        assert server.score(ready(server))["verdict"] == "pass"


# -- forwarding ----------------------------------------------------------------


def spy(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    verify = env_server.verify_with_remote_witness

    def record(*args: Any, **kwargs: Any) -> Any:
        calls.append(kwargs)
        return verify(*args, **kwargs)

    monkeypatch.setattr(env_server, "verify_with_remote_witness", record)
    return calls


@pytest.mark.parametrize("explicit", [True, False])
def test_every_score_gets_the_pins_and_one_shared_registry(
    tmp_path: Path,
    problem: ProblemSpec,
    workers: list[FakeWorker],
    monkeypatch: pytest.MonkeyPatch,
    explicit: bool,
) -> None:
    calls = spy(monkeypatch)
    nonces: list[str] = []
    sign_all(workers, lambda body, _: nonces.append(body["request_nonce"]))
    options: dict[str, Any] = {"trusted_witness_pubkeys": (PIN,)}
    if explicit:
        options["require_signed_witness"] = True
    with make_server(tmp_path, problem, workers, hostile=True, **options) as server:
        for value in (5, 6):
            scored = server.score(ready(server, value))
            assert scored["verdict"] == "pass" and scored["security_acceptance"] is True
            assert cast(dict[str, Any], scored["anti_vacuity"])["hostile_runs"] == 1
        assert len(calls) == 2
        for call in calls:
            assert call["trusted_witness_pubkeys"] == (PIN,)
            assert call["require_signed_witness"] is True
            assert call["seen_nonces"] is server._seen_nonces
        assert len(nonces) == 4 and server._seen_nonces == set(nonces)


def test_defaults_still_accept_unsigned_workers(
    tmp_path: Path,
    problem: ProblemSpec,
    workers: list[FakeWorker],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = spy(monkeypatch)
    with make_server(tmp_path, problem, workers) as server:
        scored = server.score(ready(server))
        assert scored["verdict"] == "pass" and scored["trainable"] is True
        assert calls[0]["trusted_witness_pubkeys"] is None
        assert calls[0]["require_signed_witness"] is False
        assert not server._seen_nonces


def test_one_shot_iterator_of_pins_is_kept(
    tmp_path: Path, problem: ProblemSpec, workers: list[FakeWorker]
) -> None:
    sign_all(workers)
    pins = (key for key in (PIN, PIN.upper(), OTHER))
    with make_server(tmp_path, problem, workers, trusted_witness_pubkeys=pins) as server:
        assert server._trusted_witness_pubkeys == (PIN, OTHER)
        for value in (5, 6):
            assert server.score(ready(server, value))["verdict"] == "pass"


def test_oracle_floor_requires_signatures_and_hostile_proof(
    tmp_path: Path,
    problem: ProblemSpec,
    workers: list[FakeWorker],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = spy(monkeypatch)
    sign_all(workers)
    options: dict[str, Any] = {
        "evidence_floor": EvidenceLevel.VERIFIED_ORACLE,
        "trusted_witness_pubkeys": (PIN,),
        "require_signed_witness": False,
    }
    with make_server(tmp_path / "a", problem, workers, hostile=True, **options) as server:
        scored = server.score(ready(server))
        assert scored["evidence_level"] == EvidenceLevel.VERIFIED_ORACLE
        assert scored["trainable"] is True
        assert cast(dict[str, Any], scored["info"])["promoted"] is True
    with make_server(tmp_path / "b", problem, workers, **options) as server:
        # Signed, but without a hostile replay this is only LIMITED evidence.
        scored = server.score(ready(server))
        assert scored["verdict"] == "pass" and scored["trainable"] is False
        assert cast(dict[str, Any], scored["info"])["promoted"] is False
    assert [call["require_signed_witness"] for call in calls] == [True, True]


def test_lower_floor_still_needs_no_pins(tmp_path: Path, problem: ProblemSpec) -> None:
    server = make_server(tmp_path, problem, [], evidence_floor=EvidenceLevel.REPLICATED)
    try:
        assert server._require_signed_witness is False
    finally:
        server._httpd.server_close()


# -- refusal of untrusted replies ------------------------------------------------


def unsign(body: dict[str, Any], envelope: dict[str, Any]) -> None:
    for name in ("request_nonce", "signer_pubkey_hex", "signature_hex", "envelope_signature_hex"):
        envelope.pop(name)


def drop_key(body: dict[str, Any], envelope: dict[str, Any]) -> None:
    envelope.pop("signer_pubkey_hex")


def other_signer(body: dict[str, Any], envelope: dict[str, Any]) -> None:
    sign_reply(body, envelope, OTHER_KEY)


@pytest.mark.parametrize("only_hostile", [False, True], ids=["primary", "hostile"])
@pytest.mark.parametrize("tamper", [unsign, drop_key, other_signer])
def test_unsigned_or_unpinned_reply_earns_nothing(
    tmp_path: Path,
    problem: ProblemSpec,
    workers: list[FakeWorker],
    tamper: Reply,
    only_hostile: bool,
) -> None:
    def reply(body: dict[str, Any], envelope: dict[str, Any]) -> None:
        if not only_hostile or body.get("hostile_parent_nonce"):
            tamper(body, envelope)

    sign_all(workers, reply)
    options: dict[str, Any] = {"trusted_witness_pubkeys": (PIN,), "require_signed_witness": True}
    with make_server(tmp_path, problem, workers, hostile=True, **options) as server:
        assert refused(server.score(ready(server)))
    assert sum(len(w.verifies) for w in workers) == (2 if only_hostile else 1)


@pytest.mark.parametrize("pins", [{"robot-swarm-1": OTHER, "robot-swarm-2": OTHER}, {"gone": PIN}])
def test_host_pins_refuse_a_changed_key_and_an_unexpected_host(
    tmp_path: Path, problem: ProblemSpec, workers: list[FakeWorker], pins: dict[str, str]
) -> None:
    sign_all(workers)
    with make_server(tmp_path, problem, workers, trusted_witness_pubkeys=pins) as server:
        scored = server.score(ready(server))
    assert refused(scored) and "not trusted" in str(scored["failure_reason"])


@pytest.mark.parametrize("key", [PIN, OTHER], ids=["pinned", "other"])
def test_pins_may_be_keyed_by_daemon_id(
    tmp_path: Path, problem: ProblemSpec, workers: list[FakeWorker], key: str
) -> None:
    sign_all(workers)
    pins = {w.daemon_id: key for w in workers}
    with make_server(tmp_path, problem, workers, trusted_witness_pubkeys=pins) as server:
        scored = server.score(ready(server))
    if key == PIN:
        assert scored["verdict"] == "pass" and scored["trainable"] is True
        assert cast(dict[str, Any], scored["info"])["promoted"] is True
    else:
        assert refused(scored) and "not trusted" in str(scored["failure_reason"])


def test_key_advertised_by_health_is_not_trusted(
    tmp_path: Path,
    problem: ProblemSpec,
    workers: list[FakeWorker],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Discovery and the reply agree on one key, but the operator never pinned it."""

    def advertise(worker: FakeWorker) -> Callable[..., tuple[int, dict[str, Any]]]:
        route = worker.route

        def reply(method: str, path: str, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
            code, payload = route(method, path, body)
            if path == "/v1/health":
                payload["witness_pubkey_hex"] = OTHER
            return code, payload

        return reply

    sign_all(workers, other_signer)
    for worker in workers:
        monkeypatch.setattr(worker, "route", advertise(worker))
    with make_server(tmp_path, problem, workers, trusted_witness_pubkeys=(PIN,)) as server:
        scored = server.score(ready(server))
        assert {server._pool.pinned_witness_pubkey(w.daemon_id) for w in workers} == {OTHER}
        assert server._trusted_witness_pubkeys == (PIN,)
    assert refused(scored) and "not trusted" in str(scored["failure_reason"])


@pytest.mark.parametrize("trusted", [True, False])
def test_alternate_lane_is_held_to_the_same_pins(
    tmp_path: Path,
    problem: ProblemSpec,
    workers: list[FakeWorker],
    monkeypatch: pytest.MonkeyPatch,
    trusted: bool,
) -> None:
    root = tmp_path / "node3"
    root.mkdir()
    third = FakeWorker(node="robot-swarm-3", root=root).start()
    lanes = [workers[1], third]
    asked: list[str] = []

    def busy_once(lane: FakeWorker) -> Callable[..., tuple[int, dict[str, Any]]]:
        route = lane.route

        def reply(method: str, path: str, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
            if path != "/v1/verify":
                return route(method, path, body)
            asked.append(lane.node)
            if len(asked) == 1:
                return 503, {"error": "busy"}
            code, envelope = route(method, path, body)
            if not trusted:
                sign_reply(body, envelope, OTHER_KEY)
            return code, envelope

        return reply

    try:
        sign_all(lanes)
        for lane in lanes:
            monkeypatch.setattr(lane, "route", busy_once(lane))
        with make_server(
            tmp_path,
            problem,
            [*workers, third],
            witness_host=",".join(lane.node for lane in lanes),
            trusted_witness_pubkeys={lane.node: PIN for lane in lanes},
        ) as server:
            scored = server.score(ready(server))
        assert sorted(asked) == sorted(lane.node for lane in lanes)
        assert scored["verdict"] == "pass" if trusted else refused(scored)
    finally:
        third.stop()


# -- nonces ----------------------------------------------------------------------


@pytest.mark.parametrize("history", ["unsigned", "unpinned"])
@pytest.mark.parametrize("shape", ["keys", "host", "daemon"])
def test_untrusted_ledger_history_does_not_move_the_frontier(
    tmp_path: Path,
    problem: ProblemSpec,
    workers: list[FakeWorker],
    history: str,
    shape: str,
) -> None:
    """A better PASS that the pins do not cover is already in the shared ledger."""
    if history == "unpinned":
        sign_all(workers, other_signer)
    with make_server(tmp_path, problem, workers) as server:
        before = cast(dict[str, Any], server.score(ready(server, 9))["info"])
        assert before["promoted"] is True and before["marginal_delta"] == 8.0

    sign_all(workers)
    pins: object = {
        "keys": (PIN,),
        "host": {w.node: PIN for w in workers},
        "daemon": {w.daemon_id: PIN for w in workers},
    }[shape]
    with make_server(tmp_path, problem, workers, trusted_witness_pubkeys=pins) as server:
        first = cast(dict[str, Any], server.score(ready(server, 5))["info"])
        assert first["promoted"] is True and first["marginal_delta"] == 4.0
        assert first["frontier_reward"] > 0
        # Pinned history still counts.
        second = cast(dict[str, Any], server.score(ready(server, 4))["info"])
        assert second["promoted"] is False and second["marginal_delta"] == 0.0


def test_pinned_server_still_records_results_that_cannot_promote(
    tmp_path: Path, problem: ProblemSpec, workers: list[FakeWorker]
) -> None:
    """A signed FAIL, and a same-node PASS whose signature the local cap removed."""
    sign_all(workers)
    pins = {w.node: PIN for w in workers}
    with make_server(tmp_path, problem, workers, trusted_witness_pubkeys=pins) as server:
        env_id = ready(server)
        args = {"path": "value.txt", "content": "not a number\n"}
        server.step(env_id, {"tool": "write_file", "args": args})
        scored = server.score(env_id)
        assert scored["verdict"] == "fail" and scored["reward"] == 0.0
    with make_server(
        tmp_path,
        problem,
        workers[:1],
        hostile=True,
        trusted_witness_pubkeys=pins,
        allow_same_node_witness=True,
    ) as server:
        scored = server.score(ready(server))
        assert scored["verdict"] == "pass" and scored["security_acceptance"] is False
        assert scored["trainable"] is False
        assert cast(dict[str, Any], scored["info"])["promoted"] is False


def fixed_nonce(seen: set[str] | None = None) -> str:
    return NONCE


def test_nonce_of_an_earlier_score_is_refused(
    tmp_path: Path,
    problem: ProblemSpec,
    workers: list[FakeWorker],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sign_all(workers)
    monkeypatch.setattr(live, "_fresh_request_nonce", fixed_nonce)
    with make_server(tmp_path, problem, workers, trusted_witness_pubkeys=(PIN,)) as server:
        assert server.score(ready(server, 5))["verdict"] == "pass"
        scored = server.score(ready(server, 6))
        assert refused(scored) and "replayed" in str(scored["failure_reason"])


def test_signed_reply_of_an_earlier_score_is_refused(
    tmp_path: Path, problem: ProblemSpec, workers: list[FakeWorker]
) -> None:
    first: dict[str, Any] = {}

    def replay(body: dict[str, Any], envelope: dict[str, Any]) -> None:
        if first:
            envelope.clear()
            envelope.update(first)
        else:
            first.update(copy.deepcopy(envelope))

    sign_all(workers, replay)
    with make_server(tmp_path, problem, workers, trusted_witness_pubkeys=(PIN,)) as server:
        assert server.score(ready(server))["verdict"] == "pass"
        assert refused(server.score(ready(server)))


def test_concurrent_scores_cannot_share_a_nonce(
    tmp_path: Path,
    problem: ProblemSpec,
    workers: list[FakeWorker],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both scores are past the lookup of the nonce before either one can claim it."""
    both = threading.Barrier(2, timeout=20)
    observe = live.observe_verifier_output

    def together(*args: Any, **kwargs: Any) -> Any:
        both.wait()
        return observe(*args, **kwargs)

    for worker in workers:
        worker.verify_slots = 2
    sign_all(workers)
    monkeypatch.setattr(live, "_fresh_request_nonce", fixed_nonce)
    monkeypatch.setattr(live, "observe_verifier_output", together)
    with make_server(tmp_path, problem, workers, trusted_witness_pubkeys=(PIN,)) as server:
        env_ids = [ready(server, value) for value in (5, 6)]
        with ThreadPoolExecutor(2) as threads:
            scores = list(threads.map(server.score, env_ids))
        assert sorted(cast(str, s["verdict"]) for s in scores) == ["error", "pass"]
        assert sum(refused(s) for s in scores) == 1
        assert server._seen_nonces == {NONCE}


def test_registry_claims_once_and_never_evicts() -> None:
    registry = env_server._NonceRegistry(2)
    start = threading.Barrier(8, timeout=20)

    def claim(_: int) -> bool:
        start.wait()
        try:
            registry.add("a")
        except WorkerProtocolError:
            return False
        return True

    with ThreadPoolExecutor(8) as threads:
        assert sum(threads.map(claim, range(8))) == 1
    assert not registry.full
    registry.add("b")
    assert registry.full
    with pytest.raises(RLVREnvError, match="full") as full:
        registry.add("c")
    assert full.value.status == 503
    with pytest.raises(WorkerProtocolError, match="replayed"):
        registry.add("a")
    assert registry == {"a", "b"}


@pytest.mark.parametrize("dedicated", [False, True], ids=["pair", "dedicated"])
def test_registry_that_fills_during_a_score_does_not_blame_the_witness(
    tmp_path: Path,
    problem: ProblemSpec,
    workers: list[FakeWorker],
    monkeypatch: pytest.MonkeyPatch,
    dedicated: bool,
) -> None:
    """The primary takes the last nonce, so the hostile replay cannot claim one."""
    sign_all(workers)
    monkeypatch.setattr(env_server, "_MAX_SEEN_NONCES", 1)
    with make_server(
        tmp_path,
        problem,
        workers,
        hostile=True,
        witness_host=workers[1].node if dedicated else None,
        trusted_witness_pubkeys=(PIN,),
    ) as server:
        env_id = ready(server)
        env = server._envs[env_id]
        for _ in range(2):
            with pytest.raises(RLVREnvError, match="registry full") as full:
                server.score(env_id)
            assert full.value.status == 503
            assert env.pending is None and env.scored is None
            assert env.protocol.call == "" and env.protocol.evidence == "none"
            assert env.witness_binding.failed is False
        # The retry was refused before a Witness call, and nothing was published.
        assert sum(len(w.verifies) for w in workers) == 2
        assert not (tmp_path / "ledger").exists()
        # A pair keeps its witness until close. A dedicated lane is free at once.
        assert sum(len(n.bookings) for n in server._pool.nodes) == (0 if dedicated else 1)
        assert server.close(env_id)["session_released"] is True
        for node in server._pool.nodes:
            assert node.healthy and not node.failures and not node.witness_retry_at
            assert not node.inflight and not node.bookings
        assert not server._reservations and not server._envs
        # The same pair can be booked again.
        assert server.close(ready(server, 6))["session_released"] is True
    assert server._server.state.status == "stopped"


def test_registry_that_fills_during_a_score_gives_trainers_an_untrainable_record(
    tmp_path: Path,
    problem: ProblemSpec,
    workers: list[FakeWorker],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sign_all(workers)
    monkeypatch.setattr(env_server, "_MAX_SEEN_NONCES", 1)
    action = {"tool": "write_file", "args": {"path": "value.txt", "content": "5\n"}}
    with make_server(
        tmp_path, problem, workers, hostile=True, trusted_witness_pubkeys=(PIN,)
    ) as server:
        record = verifiers_rollout_adapter(
            RLVREnvClient(server.url), "toy", lambda _: json.dumps(action), max_turns=1
        )
        assert record["reward"] is None and record["trainable"] is False
        info = cast(dict[str, Any], record["info"])
        assert info["status"] == 503 and "registry full" in info["error"]
        assert sum(len(w.verifies) for w in workers) == 2
        assert not server._reservations
        assert all(not n.inflight and not n.failures for n in server._pool.nodes)


def test_full_registry_refuses_a_score_before_any_witness_call(
    tmp_path: Path,
    problem: ProblemSpec,
    workers: list[FakeWorker],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sign_all(workers)
    monkeypatch.setattr(env_server, "_MAX_SEEN_NONCES", 1)
    with make_server(tmp_path, problem, workers, trusted_witness_pubkeys=(PIN,)) as server:
        first = ready(server, 5)
        score = server.score(first)
        assert score["verdict"] == "pass"
        second = ready(server, 6)
        for _ in range(2):
            with pytest.raises(RLVREnvError, match="registry full") as full:
                server.score(second)
            assert full.value.status == 503
        assert sum(len(w.verifies) for w in workers) == 1
        # A committed score needs no new nonce, and the refused environment still closes.
        assert server.score(first) == score
        assert server.close(second)["session_released"] is True
        server.close(first)
        assert all(not n.inflight for n in server._pool.nodes) and not server._reservations
