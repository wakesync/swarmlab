"""``llm.turn`` names the model that answered, and carries no name when that is unclear.

Every case runs the real FleetRunner with scripted chat and reads the turns back from its
telemetry database. Workers are in-memory stubs. Recorded events stay as written.
"""

from __future__ import annotations

import ast
import inspect
import io
import json
import textwrap
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from swarmlab.cluster.fleet_runner import FleetConfig, FleetRunner, FleetTask, NodePool
from swarmlab.cluster.live_gate import PatchGuardGate
from swarmlab.contracts import HarnessPolicy
from swarmlab.harness import live_agent
from swarmlab.harness.live_agent import (
    AgentLimits,
    ChatClient,
    ChatCompletion,
    OpenAICompatibleLLMClient,
    RemoteWorkerClient,
    RepoSource,
)
from swarmlab.rlvr import distill
from swarmlab.telemetry.flusher import flush_bundle, load_and_verify_bundle
from swarmlab.telemetry.schema import EventKind
from swarmlab.telemetry.store import TelemetryStore
from test_harness_policy_live_wiring import VALID_DIFF, PolicyAwareClient, _pass_verify
from test_live_agent_and_rlvr import FakeLLM, tool_call
from test_two_stage_witness import StubWorker, _make_problem, _tool_turn

pytestmark = pytest.mark.slow

type Fields = dict[str, Any]

REQUESTED = "requested-model"
QWEN = "qwen/qwen3-coder"
SHUT = "claude-opus-5-6"
OPEN = "open_weight_oss"
CLOSED = "closed_frontier_quarantined"
UNVERIFIED = "unverified_quarantined"
# Fake credentials, joined here so that no key-shaped text is in the repository.
TOKEN = "worker-" + "q7Zp" * 8
SK = "sk-" + "a1B2" * 8
HF = "hf_" + "z" * 24
ROUTER_KEYS = ("served_model", "provider_model", "rights_class")
TURN_KEYS = {
    "event",
    "rollout_id",
    "problem_id",
    "turn",
    "turn_index",
    "prompt_tokens",
    "completion_tokens",
    "cost_usd",
    "cost_source",
    "latency_ms",
    "tool_calls",
}


def _turns(db: Path, run_id: str) -> list[Fields]:
    with TelemetryStore(db) as store:
        return [e.payload for e in store.iter_events(run_id) if e.kind is EventKind.LLM_TURN]


def _leg(root: Path, run_id: str = "served") -> Fields:
    with TelemetryStore(root / "telemetry.sqlite") as store:
        legs = [e.payload for e in store.iter_events(run_id) if e.kind is EventKind.LEG_COMPLETED]
    assert len(legs) == 1
    return legs[0]


def _run(
    root: Path,
    llm: ChatClient,
    *,
    escalation: ChatClient | None = None,
    run_id: str = "served",
    max_turns: int = 4,
    verify: Callable[[str, str], tuple[int, str, bool, bool]] = _pass_verify,
) -> list[Fields]:
    """Run one episode and return its persisted ``llm.turn`` payloads."""
    problem = _make_problem()
    work = StubWorker("work", "d-work", problem.base_sha, diff_text=VALID_DIFF)
    witness = StubWorker("wit", "d-wit", problem.base_sha, verify_handler=verify)
    urls = ("http://w1:18910", "http://w2:18910")
    root.mkdir(parents=True, exist_ok=True)
    policy = HarnessPolicy(
        escalate_model_on_stall=True, escalation_turn=2, max_turns=4, turn0_brief_enabled=False
    )
    FleetRunner(
        FleetConfig(
            worker_urls=urls,
            tasks=(FleetTask(problem, RepoSource.from_problem(problem), PatchGuardGate()),),
            ledger_root=root / "ledger",
            llm_factory=lambda _: llm,
            escalation_llm_factory=None if escalation is None else lambda _: escalation,
            harness_policy=None if escalation is None else policy,
            limits=AgentLimits(max_turns=max_turns),
            episodes=1,
            concurrency=1,
            max_budget_usd=1.0,
            telemetry_db=root / "telemetry.sqlite",
            run_id=run_id,
            worker_token=TOKEN,
        ),
        pool=NodePool(
            urls,
            client_factory=lambda url: cast(RemoteWorkerClient, work if "w1" in url else witness),
        ),
    ).run()
    return _turns(root / "telemetry.sqlite", run_id)


def _chat(*served: Fields, model_name: str = REQUESTED) -> PolicyAwareClient:
    """One scripted turn per entry. The last one finishes the episode."""
    turns: list[ChatCompletion] = []
    for i, fields in enumerate(served):
        last = i == len(served) - 1
        turn = _tool_turn("finish", {"summary": "s"}) if last else _tool_turn("bash", {"cmd": "ls"})
        turns.append(replace(turn, model=model_name, **fields))
    return PolicyAwareClient(turns, model_name=model_name)


def _names(turns: Sequence[Fields]) -> list[str | bool | None]:
    """What each turn says about its model, in order. No other key may appear.

    A string is the value of both names. ``False`` is the recorded failed check, without
    names. ``None`` means that all three keys are absent.
    """
    assert [t["turn"] for t in turns] == list(range(len(turns)))
    names: list[str | bool | None] = []
    for turn in turns:
        found = set(turn) - TURN_KEYS - {"spend_provenance"}
        assert set(turn) >= TURN_KEYS
        if found == {"provider_model_verified"}:
            assert turn["provider_model_verified"] is False
            names.append(False)
            continue
        assert found in (set[str](), {"served_model", "provider_model"})
        assert not found or turn["served_model"] == turn["provider_model"] is not None
        names.append(turn.get("served_model"))
    return names


def _same(name: object, rights: str | None = None, **more: object) -> Fields:
    label = {} if rights is None else {"rights_class": rights}
    return {"served_model": name, "provider_model": name, **label, **more}


# The contract's paired table: a clear turn, then one that differs only in the named point.
PAIRS = [
    pytest.param(_same("m"), {"served_model": "m"}, id="only-served_model"),
    pytest.param(_same("m"), {"provider_model": "m"}, id="only-provider_model"),
    pytest.param(_same(SHUT, CLOSED), {"rights_class": CLOSED}, id="closed-label-without-names"),
    pytest.param(_same("m"), _same("m") | {"provider_model": "n"}, id="different-names"),
    pytest.param(_same("m"), _same("m") | {"provider_model": "M"}, id="names-differ-only-in-case"),
    pytest.param(
        _same(QWEN, OPEN),
        _same(QWEN, OPEN) | {"provider_model": QWEN + ":free"},
        id="open-provider-adds-free",
    ),
    pytest.param(_same("m"), _same("m") | {"served_model": "unknown"}, id="unknown-served"),
    pytest.param(_same("m"), _same("m") | {"provider_model": "unknown"}, id="unknown-provider"),
    pytest.param(_same("m"), _same("unknown"), id="unknown-both"),
    pytest.param(_same("m"), _same("UnKnown"), id="unknown-both-any-case"),
    pytest.param(_same("null-model"), _same("null"), id="placeholder-null"),
    pytest.param(_same("nonesuch-7b"), _same("None"), id="placeholder-none"),
    pytest.param(_same("local/none-7b"), _same("N/A"), id="placeholder-n/a"),
    pytest.param(_same("tiered-7b"), _same("tier:frontier"), id="placeholder-tier"),
    pytest.param(_same("m"), _same("TIER:"), id="placeholder-tier-any-case"),
    pytest.param(_same(SHUT, CLOSED), _same("none", CLOSED), id="placeholder-closed-label"),
    pytest.param(_same(QWEN, CLOSED), _same(QWEN, UNVERIFIED), id="unverified_quarantined"),
    pytest.param(_same(SHUT, CLOSED), _same(SHUT, OPEN), id="closed-name-labelled-open"),
    pytest.param(_same(QWEN, OPEN), _same(QWEN, "public_domain"), id="unrecognised-label"),
    pytest.param(_same("m"), {}, id="requested-name-but-observed-names-missing"),
]
# Only JSON ``false`` is an explicit failure. Any other value but ``true`` hides the names.
FAILED = [
    pytest.param(
        _same(name, rights, provider_model_verified=True),
        _same(name, rights, provider_model_verified=value),
        False if value is False else None,
        id=f"failed-verification-{label}-{value!r}",
    )
    for name, rights, label in (
        (SHUT, CLOSED, "closed-label"),
        (QWEN, OPEN, "open-label"),
        ("m", None, "no-label"),
    )
    for value in (False, None, 1, 0, "true", "false")
]
# A failed check is recorded whatever the names look like. The rejected values are not.
FAILED_WITHOUT_NAMES = [
    pytest.param({}, id="no-names"),
    pytest.param({"served_model": "m"}, id="only-served_model"),
    pytest.param(_same("m") | {"provider_model": "n"}, id="different-names"),
    pytest.param(_same("bad model"), id="invalid-names"),
    pytest.param(_same("tier:frontier"), id="placeholder"),
    pytest.param(_same(SK), id="key"),
    pytest.param(_same("org/" + TOKEN), id="configured-secret"),
    pytest.param(_same("m", UNVERIFIED), id="unverified-label"),
    pytest.param(_same(SHUT, OPEN), id="closed-name-labelled-open"),
]


def _wire(root: Path, *metas: Fields, headers: tuple[tuple[str, str], ...] = ()) -> list[Fields]:
    """Run one episode over loopback HTTP. Every reply echoes the requested name as its model."""
    last = len(metas) - 1
    script: list[Fields] = [
        {"content": None, "tool_calls": [call], "meta": meta}
        for i, meta in enumerate(metas)
        for call in [tool_call("finish", summary="s") if i == last else tool_call("bash", cmd="ls")]
    ]
    server = FakeLLM(script, router_headers=headers).start()
    try:
        turns = _run(root, OpenAICompatibleLLMClient.local_gateway(REQUESTED, base_url=server.url))
    finally:
        server.stop()
    assert {r["model"] for r in server.requests} == {REQUESTED}
    return turns


@pytest.mark.parametrize(("clear", "unclear"), PAIRS)
def test_pair_from_the_router(tmp_path: Path, clear: Fields, unclear: Fields) -> None:
    assert _names(_wire(tmp_path, clear, unclear)) == [clear["served_model"], None]


@pytest.mark.parametrize(("passed", "other", "expected"), FAILED)
def test_only_an_explicit_failure_is_recorded(
    tmp_path: Path, passed: Fields, other: Fields, expected: bool | None
) -> None:
    turns = _wire(tmp_path, passed, other, passed)
    assert _names(turns) == [passed["served_model"], expected, passed["served_model"]]


@pytest.mark.parametrize("fields", FAILED_WITHOUT_NAMES)
def test_failure_is_recorded_without_usable_names(tmp_path: Path, fields: Fields) -> None:
    """The first turn is the control: the same reply without a failed check says nothing."""
    turns = _wire(tmp_path, fields, fields | {"provider_model_verified": False})
    assert _names(turns) == [None, False]
    raw = (tmp_path / "telemetry.sqlite").read_bytes()
    assert SK.encode() not in raw and TOKEN.encode() not in raw


def test_custom_client_reports_a_failed_check(tmp_path: Path) -> None:
    """A dispute alone is not a failed check, and a failed check alone hides the names."""
    clear = _same("m")
    chat = _chat(
        clear,
        clear | {"identity_disputed": True},
        clear | {"verification_failed": True},
        {"verification_failed": True},
    )
    assert _names(_run(tmp_path, chat)) == ["m", None, False, False]


@pytest.mark.parametrize("flag", ["verification_failed", "identity_disputed"])
def test_custom_flags_that_are_not_booleans(tmp_path: Path, flag: str) -> None:
    """They hide the names, since they are not clean, but record no failed check."""
    odd: list[object] = [0, 1, None, "", "false", "true", [], {}]
    chat = _chat(_same("m") | {flag: False}, *(_same("m") | {flag: v} for v in odd), _same("m"))
    turns = _run(tmp_path, chat, max_turns=len(odd) + 2)
    assert _names(turns) == ["m", *[None] * len(odd), "m"]


@pytest.mark.parametrize(("clear", "unclear"), PAIRS)
def test_pair_from_a_custom_client(tmp_path: Path, clear: Fields, unclear: Fields) -> None:
    assert _names(_run(tmp_path, _chat(clear, unclear))) == [clear["served_model"], None]


@pytest.mark.parametrize(
    "fields",
    [
        pytest.param(_same(SHUT, CLOSED), id="closed-model-closed-label"),
        pytest.param(_same(QWEN, OPEN), id="open-model"),
        pytest.param(_same("m"), id="no-label"),
        pytest.param(_same(QWEN + ":free", OPEN), id="suffix-kept-when-both-have-it"),
        pytest.param(_same("Org/Observed:v1.2@fp8+lora_x"), id="allowed-characters-verbatim"),
        pytest.param(_same("m" * 256), id="longest"),
        pytest.param(_same("null-model"), id="contains-null"),
        pytest.param(_same("nonesuch-7b"), id="contains-none"),
        pytest.param(_same("tiered-7b"), id="contains-tier"),
        pytest.param(_same("local/none-7b"), id="contains-none-after-slash"),
        # Rights stay quarantined for this one, but nothing contradicts the name.
        pytest.param(_same("mystery", OPEN), id="open-label-unrecognised-name"),
    ],
)
def test_clear_names_are_recorded_as_written(tmp_path: Path, fields: Fields) -> None:
    name = fields["served_model"]
    assert _names(_wire(tmp_path / "wire", fields)) == [name]
    assert _names(_run(tmp_path / "custom", _chat(fields))) == [name]


@pytest.mark.parametrize(
    "bad",
    [
        pytest.param("", id="empty"),
        pytest.param("m" * 257, id="too-long"),
        pytest.param("bad model", id="space"),
        pytest.param("model\n", id="trailing-newline"),
        pytest.param("mod\u00e9l", id="not-ascii"),
        pytest.param(7, id="not-a-string"),
        pytest.param(SK, id="key"),
        pytest.param(SK.upper(), id="key-upper"),
        pytest.param("openai/" + SK, id="key-embedded"),
        pytest.param("org/" + HF, id="token-embedded"),
        pytest.param("org/" + TOKEN + ":free", id="configured-secret"),
    ],
)
def test_invalid_or_secret_names(tmp_path: Path, bad: object) -> None:
    one = _same("m") | {"provider_model": bad}
    assert _names(_run(tmp_path, _chat(_same("m"), _same(bad), one))) == ["m", None, None]
    raw = (tmp_path / "telemetry.sqlite").read_bytes()
    for secret in (SK, SK.upper(), HF, TOKEN):
        assert secret.encode() not in raw


@pytest.mark.parametrize(
    ("header", "value", "expected"),
    [
        ("X-SwarmLab-Served-Model", "m", "m"),
        ("X-SwarmLab-Served-Model", "n", None),
        ("X-SwarmLab-Provider-Model", "n", None),
        ("X-SwarmLab-Rights-Class", CLOSED, "m"),
        ("X-SwarmLab-Rights-Class", UNVERIFIED, None),
        ("X-SwarmLab-Provider-Model-Verified", "true", "m"),
        ("X-SwarmLab-Provider-Model-Verified", "false", False),
        ("x-swarmlab-provider-model-VERIFIED", "False", False),
        ("X-SwarmLab-Provider-Model-Verified", "null", None),
        ("X-SwarmLab-Provider-Model-Verified", "0", None),
    ],
)
def test_headers_count_too(
    tmp_path: Path, header: str, value: str, expected: str | bool | None
) -> None:
    assert _names(_wire(tmp_path, _same("m"), headers=((header, value),))) == [expected]


@pytest.mark.parametrize(
    ("body", "sent", "expected"),
    [
        (True, ("true",), "m"),
        (True, ("false",), False),
        (False, ("true",), False),
        (False, ("false",), False),
        (True, ("true", "false"), False),
        (True, ("false", "true"), False),
        (None, ("true",), None),
    ],
)
def test_check_in_body_and_header(
    tmp_path: Path, body: bool | None, sent: tuple[str, ...], expected: str | bool | None
) -> None:
    headers = tuple(("X-SwarmLab-Provider-Model-Verified", value) for value in sent)
    turns = _wire(tmp_path, _same("m", provider_model_verified=body), headers=headers)
    assert _names(turns) == [expected]


def test_failed_check_in_a_header_without_any_block(tmp_path: Path) -> None:
    headers = (("X-SwarmLab-Provider-Model-Verified", "false"),)
    assert _names(_wire(tmp_path, {}, headers=headers)) == [False]


def test_closed_name_labelled_open_by_header(tmp_path: Path) -> None:
    headers = (("X-SwarmLab-Rights-Class", OPEN),)
    assert _names(_wire(tmp_path, _same(SHUT), headers=headers)) == [None]


def _rights(root: Path) -> Fields:
    """Every place that keeps the rights label and the names besides ``llm.turn``."""
    (path,) = (root / "ledger" / "transcripts").glob("*.json")
    doc = json.loads(path.read_text(encoding="utf-8"))
    leg = _leg(root)
    return {
        "leg": {k: v for k, v in leg.items() if k in ROUTER_KEYS or "verified" in k or "disp" in k},
        "transcript": {k: doc[k] for k in ROUTER_KEYS if k in doc},
        "turn_provenance": doc["transcript"]["turn_provenance"],
    }


@pytest.mark.parametrize("rights", [CLOSED, None], ids=["closed-label", "no-label"])
def test_failed_verification_hides_both_names_and_changes_no_rights(
    tmp_path: Path, rights: str | None
) -> None:
    """The twins differ only in the failed check, and only their ``llm.turn`` may differ."""
    kept = _same("m", rights)
    (passed,) = _wire(tmp_path / "passed", kept | {"provider_model_verified": True})
    (failed,) = _wire(tmp_path / "failed", kept | {"provider_model_verified": False})
    assert passed["served_model"] == passed["provider_model"] == "m"
    assert "served_model" not in failed and "provider_model" not in failed
    assert set(failed) - {"spend_provenance"} == TURN_KEYS | {"provider_model_verified"}
    assert failed["provider_model_verified"] is False
    # These are the values from before ``llm.turn`` named any model.
    unchanged = {"leg": kept, "transcript": kept, "turn_provenance": [kept]}
    assert _rights(tmp_path / "passed") == _rights(tmp_path / "failed") == unchanged


NAMES = '"served_model":"m","provider_model":"m"'
OTHER = '"served_model":"n","provider_model":"n"'
PASS, FAIL = '"provider_model_verified":true', '"provider_model_verified":false'


def _block(*members: str) -> str:
    return '"swarmlab_meta":{' + ",".join(members) + "}"


# Reply text, because a dict cannot repeat a key. An explicit failure counts wherever it is.
FAILED_ONCE = [
    pytest.param(_block(NAMES, FAIL), id="failed"),
    pytest.param(_block(NAMES, FAIL, FAIL), id="failed-twice"),
    pytest.param(_block(NAMES, FAIL, PASS), id="failed-then-passed"),
    pytest.param(_block(NAMES, PASS, FAIL), id="passed-then-failed"),
    pytest.param(_block(NAMES, FAIL, PASS.replace("true", "null")), id="failed-then-null"),
    pytest.param(_block(NAMES, PASS.replace("true", "null"), FAIL), id="null-then-failed"),
    pytest.param(_block(FAIL, NAMES, PASS), id="failed-before-the-names"),
    pytest.param(_block(FAIL, PASS), id="failed-then-passed-without-names"),
    pytest.param(_block(NAMES, FAIL) + "," + _block(NAMES, PASS), id="failed-block-first"),
    pytest.param(_block(NAMES, PASS) + "," + _block(NAMES, FAIL), id="failed-block-last"),
    pytest.param(
        _block(NAMES, FAIL, PASS) + "," + _block(NAMES, PASS), id="repeat-inside-earlier-block"
    ),
    pytest.param(_block(NAMES, FAIL) + ',"swarmlab_meta":null', id="failed-block-then-null"),
    pytest.param(
        _block(NAMES, FAIL, PASS).replace('"swarm', '"\\u0073warm'), id="escaped-failed-block"
    ),
    pytest.param(
        r'"a":"}]\\","b":["\"{",{"c":"]"}],' + _block(r'"d":"{\\\""', NAMES, FAIL, PASS),
        id="brackets-and-quotes-in-strings",
    ),
    pytest.param(
        _block('"x":{"provider_model_verified":true}', NAMES, FAIL) + "," + _block(NAMES, PASS),
        id="failed-after-a-nested-pass",
    ),
    pytest.param(
        _block(NAMES, FAIL.replace("verified", "\\u0076erified"), PASS), id="escaped-failed-key"
    ),
]
# These disagree without an explicit failure. Without the repeat each names one model clearly.
DISAGREE = [
    pytest.param(_block(NAMES, '"provider_model_verified":null', PASS), id="null-then-passed"),
    pytest.param(_block(NAMES, '"provider_model_verified":1', PASS), id="one-is-not-true"),
    pytest.param(_block('"served_model":"n"', NAMES), id="other-served-first"),
    pytest.param(_block('"provider_model":"n"', NAMES), id="other-provider-first"),
    pytest.param(_block(NAMES, '"provider_model_verified":"false"', PASS), id="text-is-not-false"),
    pytest.param(_block(OTHER, NAMES), id="other-pair-first"),
    pytest.param(_block('"served_model":"M"', NAMES), id="other-case-first"),
    pytest.param(
        _block(NAMES, f'"rights_class":"{UNVERIFIED}","rights_class":"{CLOSED}"'),
        id="unverified-label-first",
    ),
    pytest.param(
        _block(NAMES, f'"rights_class":"{OPEN}","rights_class":"{CLOSED}"'), id="open-label-first"
    ),
    pytest.param(_block('"served\\u005fmodel":"n"', NAMES), id="escaped-key"),
    pytest.param(_block(OTHER) + "," + _block(NAMES), id="other-block-first"),
    pytest.param('"swarmlab_meta":null,' + _block(NAMES), id="null-block-first"),
    pytest.param(
        _block(OTHER).replace("swarmlab_meta", "swarmlab\\u005fmeta") + "," + _block(NAMES),
        id="escaped-block-key",
    ),
]
AGREE = [
    pytest.param(_block(NAMES), id="no-repeat"),
    pytest.param(_block(NAMES, NAMES, PASS, PASS), id="equal-fields"),
    pytest.param(
        _block(NAMES, f'"rights_class":"{CLOSED}","rights_class":"{CLOSED}"'), id="equal-labels"
    ),
    pytest.param(_block('"served_model":"\\u006d"', NAMES), id="equal-after-unescaping"),
    pytest.param(
        _block(NAMES, PASS) + "," + _block(PASS, NAMES), id="equal-blocks-in-another-order"
    ),
    pytest.param(_block(NAMES, '"note":1,"note":2'), id="unrelated-field"),
    pytest.param('"served_model":"a","served_model":"b",' + _block(NAMES), id="outside-the-block"),
    pytest.param('"x":{' + _block(OTHER, FAIL) + "}," + _block(NAMES), id="nested-block"),
    pytest.param(FAIL + "," + _block(NAMES), id="check-outside-the-block"),
    pytest.param('"x":[{' + _block(FAIL) + "}]," + _block(NAMES), id="block-in-a-nested-list"),
    pytest.param(_block(_block(OTHER, FAIL), NAMES), id="block-inside-the-block"),
    pytest.param(_block('"x":{' + FAIL + "}", NAMES), id="check-inside-a-member"),
    pytest.param('"x":' + json.dumps("{" + _block(FAIL)) + "," + _block(NAMES), id="only-text"),
]


def _raw_client(monkeypatch: pytest.MonkeyPatch, *replies: str) -> OpenAICompatibleLLMClient:
    """The real client, reading each reply's exact bytes. The last one finishes the episode."""
    bodies: list[bytes] = []
    for i, meta in enumerate(replies):
        last = i == len(replies) - 1
        call = tool_call("finish", summary="s") if last else tool_call("bash", cmd="ls")
        head = {
            "model": REQUESTED,
            "choices": [{"message": {"content": None, "tool_calls": [call | {"id": "c"}]}}],
            "usage": {"prompt_tokens": 7, "completion_tokens": 3},
        }
        bodies.append((json.dumps(head)[:-1] + "," + meta + "}").encode())
    sent = iter(bodies)
    client = OpenAICompatibleLLMClient.local_gateway(REQUESTED, base_url="http://127.0.0.1:9/v1")

    def reply(*_: object, **__: object) -> io.BytesIO:
        return io.BytesIO(next(sent))

    monkeypatch.setattr(client, "_opener", SimpleNamespace(open=reply))
    return client


@pytest.mark.parametrize(
    ("text", "expected"),
    [pytest.param(*p.values, None, id=p.id) for p in DISAGREE]
    + [pytest.param(*p.values, False, id=p.id) for p in FAILED_ONCE]
    + [pytest.param(*p.values, "m", id=p.id) for p in AGREE],
)
def test_repeated_reply_fields(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, text: str, expected: str | bool | None
) -> None:
    """Only the turn's names depend on an earlier value. The completion keeps the last one."""
    assert _names(_run(tmp_path, _raw_client(monkeypatch, _block(NAMES), text))) == ["m", expected]
    last = json.dumps(json.loads("{" + text + "}"))[1:-1]
    ask = [{"role": "user", "content": "x"}]
    sent, plain = (_raw_client(monkeypatch, t).complete(ask) for t in (text, last))
    assert expected or sent.identity_disputed
    assert sent.verification_failed is (expected is False)
    same: Fields = {"latency_ms": 0, "identity_disputed": False, "verification_failed": False}
    assert replace(sent, **same) == replace(plain, **same)
    assert sent.provenance() == plain.provenance()


@pytest.mark.parametrize("rights", [CLOSED, None], ids=["closed-label", "no-label"])
def test_repeated_check_changes_no_rights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rights: str | None
) -> None:
    label = [] if rights is None else [f'"rights_class":"{rights}"']
    once, twice = _block(NAMES, *label, PASS), _block(NAMES, *label, FAIL, PASS)
    assert _names(_run(tmp_path / "once", _raw_client(monkeypatch, once))) == ["m"]
    assert _names(_run(tmp_path / "twice", _raw_client(monkeypatch, twice))) == [False]
    kept = _same("m", rights)
    unchanged = {"leg": kept, "transcript": kept, "turn_provenance": [kept]}
    assert _rights(tmp_path / "once") == _rights(tmp_path / "twice") == unchanged


def _deepest(wrap: Callable[[int], str]) -> int:
    """The deepest nesting that ordinary decoding accepts from about here."""
    low, high = 1, 100_000
    while low < high:
        middle = (low + high + 1) // 2
        try:
            json.loads(wrap(middle))
            low = middle
        except RecursionError:
            high = middle - 1
    return low


def test_unrelated_depth_neither_hides_nor_invents_a_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Replies at the limit of ordinary decoding, measured on the stack that reads them."""
    client = _raw_client(monkeypatch, *[_block(NAMES)] * 5)
    opener = client._opener.open
    checks = iter([(PASS,), (FAIL, PASS), (PASS,), (PASS, FAIL), (PASS,)])
    depths: list[int] = []

    def reply(*args: Any, **kwargs: Any) -> io.BytesIO:
        text = opener(*args, **kwargs).read().decode()
        head = text.removesuffix(_block(NAMES) + "}") + _block(NAMES, *next(checks))

        def wrap(depth: int) -> str:
            return head + ',"x":' + "[" * depth + "{}" + "]" * depth + "}"

        # A few levels short: the client decodes with other frames below it than this one.
        depths.append(_deepest(wrap) - 2)
        return io.BytesIO(wrap(depths[-1]).encode())

    monkeypatch.setattr(client, "_opener", SimpleNamespace(open=reply))
    assert _names(_run(tmp_path, client, max_turns=5)) == ["m", False, "m", False, "m"]
    assert len(depths) == 5 and min(depths) > 100


def test_every_accepted_depth_is_read_the_same_way() -> None:
    def wrap(depth: int, check: str = FAIL) -> str:
        return "{" + _block(NAMES, check, PASS) + ',"x":' + "[" * depth + "{}" + "]" * depth + "}"

    deepest = _deepest(wrap)
    for depth in (1, 100, *range(deepest - 12, deepest + 1)):
        assert live_agent._reread_identity(wrap(depth)) == (True, True)
        assert live_agent._reread_identity(wrap(depth, PASS)) == (False, False)
    # The walk itself has no limit, so depth alone is neither a dispute nor a failure.
    assert live_agent._reread_identity(wrap(200_000)) == (True, True)
    assert live_agent._reread_identity(wrap(200_000, PASS)) == (False, False)


class _Pairs(list[tuple[str, object]]):
    """A decoded object as its members, repeats included."""


def _by_decoding(text: str) -> tuple[bool, bool]:
    """The rule written with a plain recursive decode, as a reference for the walk."""

    def sent(obj: object, key: str) -> list[object]:
        return [v for k, v in obj if k == key] if isinstance(obj, _Pairs) else []

    def last(value: object) -> object:
        if isinstance(value, _Pairs):
            return {k: last(v) for k, v in value}
        return [last(v) for v in cast(list[object], value)] if isinstance(value, list) else value

    def differ(values: list[object]) -> bool:
        return len({json.dumps(last(v), sort_keys=True) for v in values}) > 1

    keys = (*ROUTER_KEYS, "provider_model_verified")
    blocks = sent(json.loads(text, object_pairs_hook=_Pairs), "swarmlab_meta")
    failed = any(v is False for b in blocks for v in sent(b, keys[-1]))
    return differ(blocks) or any(differ(sent(b, k)) for b in blocks for k in keys), failed


_SPACE = st.sampled_from(["", "", " ", "\n\t"])
_KEYS = ["swarmlab_meta", *ROUTER_KEYS, "provider_model_verified", "x", '"', "\\", "{", "]:"]
_ATOMS = ["true", "false", "null", "1", "1.0", '"m"', '"n"', '"false"', '"}"', r'"\\"', r'"\"{,"']


@st.composite
def _object(draw: st.DrawFn, values: st.SearchStrategy[str]) -> str:
    members: list[str] = []
    for key in draw(st.lists(st.sampled_from(_KEYS), max_size=5)):
        spelled = json.dumps(key)
        if draw(st.booleans()):
            spelled = '"' + "".join(f"\\u{ord(c):04x}" for c in key) + '"'
        members.append(spelled + draw(_SPACE) + ":" + draw(_SPACE) + draw(values) + draw(_SPACE))
    return "{" + draw(_SPACE) + ("," + draw(_SPACE)).join(members) + "}"


_VALUES = st.recursive(
    st.sampled_from(_ATOMS),
    lambda inner: _object(inner) | st.lists(inner, max_size=3).map(lambda v: f"[{','.join(v)}]"),
    max_leaves=12,
)


@settings(max_examples=400, deadline=None)
@given(_object(_VALUES), _object(_VALUES), _object(_VALUES))
def test_walk_agrees_with_a_full_decode(first: str, second: str, whole: str) -> None:
    both = f'{{"swarmlab_meta":{first},"x":{whole},"swarmlab_meta":{second}}}'
    for text in (whole, both, f'{{"swarmlab_meta":{first}}}'):
        assert live_agent._reread_identity(text) == _by_decoding(text)


def test_failed_check_survives_a_comparison_that_is_too_deep(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def dumps(*_: object, **__: object) -> str:
        raise RecursionError

    monkeypatch.setattr(live_agent.json, "dumps", dumps)
    for first, failed in ((PASS, False), (FAIL, True)):
        text = "{" + _block(NAMES, first) + "," + _block(NAMES, PASS) + "}"
        assert live_agent._reread_identity(text) == (True, failed)


def _literals(function: object) -> tuple[set[str], set[str]]:
    """Strings in a function's tuples, and the prefixes it tests."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(cast(Any, function))))
    nodes = list(ast.walk(tree))
    names = [e for n in nodes if isinstance(n, ast.Tuple) for e in n.elts]
    prefixes = [
        a
        for n in nodes
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "startswith"
        for a in n.args
    ]
    first, second = (
        {n.value for n in found if isinstance(n, ast.Constant) and isinstance(n.value, str)}
        for found in (names, prefixes)
    )
    return first, second


def test_placeholders_match_the_training_rule() -> None:
    """The harness may not import ``rlvr``, so its copy of the list must not drift."""
    names, prefixes = _literals(distill._concrete)
    assert names - {""} == live_agent._PLACEHOLDER_NAMES
    assert prefixes == _literals(live_agent._observed_identity)[1] == {"tier:"}
    listed = names | live_agent._PLACEHOLDER_NAMES | prefixes | {"tier:frontier"}
    shared = listed | {f"{n}-7b" for n in listed} | {f"local/{n}" for n in listed}
    shared |= {"m", "null-model", "nonesuch-7b", "tiered-7b", "local/none-7b", "tier", "nil"}
    for name in sorted(shared | {n.upper() for n in shared} | {n.title() for n in shared}):
        turn = _chat(_same(name))._turns[0]
        seen = live_agent._observed_identity(turn, turn.provenance())
        assert bool(seen) == distill._concrete(name), name


def test_leg_summary_does_not_supply_a_missing_turn(tmp_path: Path) -> None:
    clear = _same(QWEN, OPEN)
    alias = clear | {"provider_model": QWEN + ":free"}
    assert _names(_run(tmp_path, _chat(clear, alias, clear))) == [QWEN, None, QWEN]
    assert _leg(tmp_path)["served_model"] == QWEN


def test_model_switch_within_a_run_and_between_arms(tmp_path: Path) -> None:
    first, second = _same("first"), _same("second")
    arms = {
        "solo": _chat(first, first, first),
        "parallel": _chat(first, second, first),
        "swarm": _chat(second, second, second),
        "none": _chat({}, {}, {}),
    }
    seen = {arm: _names(_run(tmp_path / arm, chat, run_id=arm)) for arm, chat in arms.items()}
    assert seen == {
        "solo": ["first"] * 3,
        "parallel": ["first", "second", "first"],
        "swarm": ["second"] * 3,
        "none": [None] * 3,
    }


@pytest.mark.parametrize(
    ("escalated", "expected"),
    [
        (_same("strong"), "strong"),
        ({}, None),
        (_same("strong") | {"provider_model": "weak"}, None),
        (_same("strong") | {"verification_failed": True}, False),
    ],
)
def test_escalated_turn_records_the_model_that_answered(
    tmp_path: Path, escalated: Fields, expected: str | bool | None
) -> None:
    weak = _chat(_same("weak"), _same("weak"), model_name="tier:work")
    strong = _chat(escalated, model_name="tier:strong")
    turns = _run(tmp_path, weak, escalation=strong)
    assert weak.calls == strong.calls == 1
    assert _names(turns) == ["weak", expected]


def test_aborted_escalation_still_names_the_model_that_answered(tmp_path: Path) -> None:
    """Crossing the rights lane still ends the episode. The identity of the paid turn is clear."""
    strong = _chat(_same(SHUT, CLOSED))
    turns = _run(tmp_path, _chat(_same(QWEN, OPEN), {}), escalation=strong)
    assert _names(turns) == [QWEN, SHUT]
    leg = _leg(tmp_path)
    assert leg["stop_reason"] == "llm_error" and leg["attempt_id"] is None
    assert leg["rights_class"] == CLOSED and "served_model" not in leg


def test_public_summary_leaves_the_names_out(tmp_path: Path) -> None:
    """Runs with and without the names both export, and the summary schema stays closed."""
    for run_id, fields in (
        ("run-1", _same("m")),
        ("run-2", {}),
        ("run-3", {"verification_failed": True}),
    ):
        root = tmp_path / run_id
        assert len(_run(root, _chat(fields), run_id=run_id)) == 1
        with TelemetryStore(root / "telemetry.sqlite") as store:
            flush_bundle(store.iter_events(run_id), root / "dvr", run_id)
        bundle = load_and_verify_bundle(root / "dvr", run_id)
        (turn,) = (e.payload for e in bundle.events if e.kind is EventKind.LLM_TURN)
        assert turn["prompt_tokens"] == 10 and not {*ROUTER_KEYS, "provider_model_verified"} & set(
            turn
        )
