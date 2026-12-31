"""Offline conformance and tamper cases for all three Slice 3 documents."""

from __future__ import annotations

import hashlib
import json
import traceback
from copy import deepcopy
from typing import Any, cast

import pytest
from pydantic import ValidationError

from swarmlab.contracts.mission_control import PublicLeakError, assert_public_safe, mission_sha256
from swarmlab.contracts.training_mission import (
    MAX_TRAINING_BYTES,
    ElasticInferMetricsDocument,
    PromotionChainDocument,
    PromotionLink,
    TrainingCurveDocument,
    TrainingDocument,
    TrainingPoint,
    TrainingSeries,
    canonical_training_bytes,
    link_sha256,
    parse_training_document,
    training_sha256,
)

type Obj = dict[str, Any]

_A = "a" * 64
_B = "b" * 64
_C = "c" * 64
_D = "d" * 64
_NOW = "2026-01-01T00:00:00Z"
_LATER = "2026-01-02T00:00:00Z"
_CANARY = "sk" + "-proj-canaryTokenValue1234567890"
_MAX = 2**53 - 1


def _series() -> Obj:
    return dict(
        run_id="run1",
        arm="control",
        seed=0,
        base_model="tiny",
        dataset_sha256=_A,
        config_sha256=_B,
        points=[
            dict(
                step=0,
                tokens=0,
                train_loss=2.0,
                reward_mean=-1.0,
                held_out_score=0.5,
                wall_s=0.0,
                usd=0.0,
            ),
            dict(
                step=1,
                tokens=10,
                train_loss=1.0,
                reward_mean=1.0,
                held_out_score=0.75,
                wall_s=2.0,
                usd=0.1,
            ),
        ],
        promotion=dict(
            candidate_sha256=_C,
            candidate_step=1,
            baseline_score=0.5,
            decision="promote",
            receipt_id="receipt1",
            held_out_delta=0.25,
            interval=[0.125, 0.5],
        ),
    )


def _curve() -> Obj:
    return dict(schema="swarmlab.training-curve.v1", series=[_series()])


def _rung() -> Obj:
    return dict(
        schema="swarmlab.elastic_infer_metrics.v1",
        aggregate_tok_s=100.0,
        prefix_cache_hit_pct=50.0,
        ttft_p50_ms=2.0,
        ttft_p95_ms=4.0,
        usd_per_mtok=1.0,
        preemptions=0,
        cold_start_s=3.0,
        gpu_count=1,
        hardware_class="gpu-A",
        measured_at=_NOW,
    )


def _evidence() -> list[Obj]:
    gain = dict(
        kind="gain",
        run_id="eval1",
        evaluator_id="judge1",
        receipt_id="receipt1",
        candidate_sha256=_C,
        baseline_sha256=_D,
        baseline_score=0.5,
        held_out_score=0.75,
        measured_at=_NOW,
    )
    return [
        dict(kind="traces", dataset_sha256=_A),
        dict(kind="config", config_sha256=_B),
        gain,
        dict(
            gain,
            kind="rerun",
            run_id="eval2",
            evaluator_id="judge2",
            receipt_id="receipt2",
            measured_at=_LATER,
        ),
        dict(kind="swarm", run_id="swarm1", model_sha256=_C, started_at="2026-01-03T00:00:00Z"),
    ]


def _chain(items: list[Obj] | None = None) -> Obj:
    links: list[Obj] = []
    previous = None
    for evidence in _evidence() if items is None else items:
        link: Obj = dict(previous_sha256=previous, evidence=evidence)
        previous = mission_sha256(link)
        links.append(dict(link, sha256=previous))
    return dict(schema="swarmlab.promotion_chain.v1", links=links, loop_closed=len(links) == 5)


def _parse(obj: Obj) -> TrainingDocument:
    return parse_training_document(json.dumps(obj))


def _bad(obj: Obj) -> None:
    with pytest.raises(ValueError):
        _parse(obj)


@pytest.mark.parametrize("obj", [_curve(), _rung(), _chain()])
def test_public_roundtrip_and_order(obj: Obj) -> None:
    assert_public_safe(obj)
    doc = _parse(obj)
    assert_public_safe(doc)
    data = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()
    assert canonical_training_bytes(doc) == data
    assert training_sha256(doc) == hashlib.sha256(data).hexdigest()
    assert parse_training_document(data) == doc == _parse(dict(reversed(obj.items())))
    with pytest.raises(ValidationError):
        doc.__setattr__("schema_id", "other")


@pytest.mark.parametrize(
    ("obj", "path"),
    [
        (_curve(), ("series", 0, "base_model")),
        (_rung(), ("hardware_class",)),
        (_chain(), ("links", 2, "evidence", "evaluator_id")),
    ],
)
def test_canary_under_new_names(obj: Obj, path: tuple[str | int, ...]) -> None:
    target: Any = deepcopy(obj)
    root = target
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = _CANARY
    with pytest.raises(PublicLeakError) as leak:
        assert_public_safe(root)
    assert _CANARY not in str(leak.value)
    assert "<key>" in str(leak.value)
    with pytest.raises(ValueError) as exc:
        _parse(root)
    assert _CANARY not in str(exc.value) and exc.value.__context__ is None


@pytest.mark.parametrize("obj", [_curve(), _rung(), _chain()])
def test_unknown_keys_even_when_benign(obj: Obj) -> None:
    _bad(dict(obj, unexpected=1))
    with pytest.raises(ValueError) as exc:
        _parse({**obj, _CANARY: 1})
    assert _CANARY not in str(exc.value)


def test_nested_extras_and_hidden_key() -> None:
    for path in ("points", "promotion", "identity"):
        series = _series()
        target = series["points"][0] if path == "points" else series.get(path, series)
        target["unexpected"] = 1
        _bad(dict(_curve(), series=[series]))
    with pytest.raises(ValidationError) as exc:
        TrainingPoint.model_validate({"step": 0, _CANARY: 2})
    assert _CANARY not in str(exc.value)


@pytest.mark.parametrize(
    "raw", [b"\xff", b"{}{}", b"[]", b"{}", b'{"schema":"wrong"}', b"[" * 2000, b"\xef\xbb\xbf{}"]
)
def test_invalid_wire(raw: bytes) -> None:
    with pytest.raises(ValueError):
        parse_training_document(raw)


@pytest.mark.parametrize(
    "injection",
    [
        '"seed": 0, "seed": 0',
        '"seed": 0, "s\\u0065ed": 0',
        '"seed": NaN',
        '"seed": Infinity',
        '"seed": -Infinity',
        '"seed": 1e999',
        '"seed": ' + "9" * 5000,
    ],
    ids=["duplicate", "escaped", "nan", "inf", "negative-inf", "overflow", "huge"],
)
def test_strict_nested_json(injection: str) -> None:
    with pytest.raises(ValueError):
        parse_training_document(json.dumps(_curve()).replace('"seed": 0', injection))


def test_size_exact_before_json(monkeypatch: pytest.MonkeyPatch) -> None:
    raw = json.dumps(_rung()).encode().ljust(MAX_TRAINING_BYTES)
    assert isinstance(parse_training_document(raw), ElasticInferMetricsDocument)

    def forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail("parsed oversized document")

    monkeypatch.setattr(json, "loads", forbidden)
    for oversized in (raw + b" ", raw.decode()[:-1] + "\u00e9"):
        with pytest.raises(ValueError):
            parse_training_document(oversized)


@pytest.mark.parametrize(
    ("sizes", "ok"),
    [
        ([], False),
        ([0], False),
        ([1], True),
        ([512], True),
        ([513], False),
        ([512] * 4, True),
        ([512] * 4 + [1], False),
    ],
)
def test_point_limits(sizes: list[int], ok: bool) -> None:
    obj = _curve()
    obj["series"] = [
        dict(
            _series(),
            seed=i,
            points=[{"step": j} for j in range(size)],
            promotion={"decision": "pending"},
        )
        for i, size in enumerate(sizes)
    ]
    if ok:
        assert isinstance(_parse(obj), TrainingCurveDocument)
    else:
        _bad(obj)


def test_missing_not_zero_and_duplicate_identity() -> None:
    series = dict(_series(), points=[dict(step=0)], promotion=dict(decision="pending"))
    obj = dict(_curve(), series=[series])
    decoded = json.loads(canonical_training_bytes(_parse(obj)))["series"][0]
    assert decoded["points"][0] == dict(
        step=0,
        tokens=None,
        train_loss=None,
        reward_mean=None,
        held_out_score=None,
        wall_s=None,
        usd=None,
    )
    assert decoded["promotion"]["held_out_delta"] is None
    _bad(dict(obj, series=[series, series]))
    rung = _rung()
    del rung["preemptions"]
    assert json.loads(canonical_training_bytes(_parse(rung)))["preemptions"] is None


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("step", 0),
        ("step", -1),
        ("tokens", False),
        ("step", True),
        ("step", 1.0),
        ("step", "1"),
        ("tokens", _MAX + 1),
        ("train_loss", -_MAX - 1),
        ("train_loss", _MAX + 1),
        ("reward_mean", True),
        ("held_out_score", 1.1),
        ("held_out_score", -0.01),
        ("usd", -1),
        ("wall_s", -1),
    ],
)
def test_bad_point(key: str, value: object) -> None:
    obj = _curve()
    obj["series"][0]["points"][1][key] = value
    _bad(obj)


@pytest.mark.parametrize("key", ["tokens", "wall_s", "usd", "step"])
def test_cumulative_order_across_gap(key: str) -> None:
    obj = _curve()
    obj["series"][0]["points"] = [{"step": 0, key: 3}, {"step": 4}, {"step": 5, key: 2}]
    obj["series"][0]["promotion"] = {"decision": "pending"}
    _bad(obj)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf"), 10**400])
def test_direct_nonfinite(value: float | int) -> None:
    for field in ("train_loss", "reward_mean"):
        with pytest.raises(ValidationError):
            TrainingPoint.model_validate({"step": 0, field: value})


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("seed", False),
        ("seed", -1),
        ("seed", _MAX + 1),
        ("config_sha256", "a" * 63),
        ("dataset_sha256", "A" * 64),
        ("arm", ""),
        ("base_model", "a" * 129),
    ],
)
def test_identity(key: str, value: object) -> None:
    _bad(dict(_curve(), series=[{**_series(), key: value}]))


@pytest.mark.parametrize(
    "change",
    [
        dict(held_out_delta=None, interval=None),
        dict(held_out_delta=0, interval=[0, 0]),
        dict(held_out_delta=-0.1, interval=[-0.2, -0.05]),
        dict(interval=[0, 0.5]),
        dict(interval=[0.4, 0.5]),
        dict(interval=[0.5, 0.1]),
        dict(interval=[0.1, 1.1]),
        dict(interval=None),
        dict(held_out_delta=1, interval=[1, 1]),
        dict(receipt_id=None),
        dict(candidate_sha256=None),
    ],
)
def test_falling_loss_cannot_promote(change: Obj) -> None:
    obj = _curve()
    obj["series"][0]["promotion"].update(change)
    _bad(obj)


def test_no_measurement_and_rejection() -> None:
    obj = _curve()
    for point in obj["series"][0]["points"]:
        del point["held_out_score"]
    _bad(obj)
    obj["series"][0]["promotion"] = dict(
        decision="reject", held_out_delta=-1.0, interval=[-1.0, 0.0]
    )
    assert isinstance(_parse(obj), TrainingCurveDocument)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("gpu_count", 0),
        ("gpu_count", True),
        ("preemptions", -1),
        ("preemptions", _MAX + 1),
        ("ttft_p50_ms", 5),
        ("prefix_cache_hit_pct", -0.01),
        ("prefix_cache_hit_pct", 100.01),
        ("aggregate_tok_s", -1),
        ("cold_start_s", -1),
        ("usd_per_mtok", -1),
        ("measured_at", "2026-02-29T00:00:00Z"),
        ("measured_at", _NOW[:-1]),
        ("measured_at", _NOW[:-1] + ".001Z"),
        ("hardware_class", "node.internal"),
        ("hardware_class", "192.0.2.1"),
        ("host", "test"),
        ("ip", "test"),
        ("account", "test"),
    ],
)
def test_bad_rung(key: str, value: object) -> None:
    _bad({**_rung(), key: value})


@pytest.mark.parametrize("edge", [0, 1])
def test_inclusive_edges(edge: int) -> None:
    assert TrainingPoint(
        step=_MAX, tokens=_MAX, held_out_score=edge, train_loss=0, reward_mean=-_MAX
    )
    assert _parse(dict(_rung(), prefix_cache_hit_pct=edge * 100, ttft_p50_ms=4, preemptions=_MAX))
    series = dict(
        _series(),
        seed=_MAX,
        arm="a" * 128,
        promotion=dict(
            _series()["promotion"], baseline_score=0.0, held_out_delta=1, interval=[1, 1]
        ),
    )
    series["points"][-1]["held_out_score"] = 1.0
    assert _parse(dict(_curve(), series=[series]))


@pytest.mark.parametrize("length", range(6))
def test_only_complete_prefix_closes(length: int) -> None:
    obj = _chain(_evidence()[:length])
    doc = _parse(obj)
    assert isinstance(doc, PromotionChainDocument)
    assert doc.loop_closed is (length == 5)
    for link in doc.links:
        assert link_sha256(link.previous_sha256, link.evidence) == link.sha256
    _bad(dict(obj, loop_closed=not doc.loop_closed))
    _bad(dict(obj, loop_closed=int(doc.loop_closed)))


@pytest.mark.parametrize("index", range(5))
def test_tamper_any_link(index: int) -> None:
    obj = _chain()
    obj["links"][index]["sha256"] = _A
    _bad(obj)
    obj = _chain()
    link = obj["links"][index]
    link["previous_sha256"] = _A
    link["sha256"] = mission_sha256(dict(previous_sha256=_A, evidence=link["evidence"]))
    _bad(obj)
    items = _evidence()
    items.pop(index)
    _bad(dict(_chain(items), loop_closed=True))
    if index < 4:
        _bad(_chain(items))


def test_reordered_even_when_rehashed_or_overlong() -> None:
    items = _evidence()
    items[0], items[1] = items[1], items[0]
    _bad(_chain(items))
    _bad(_chain([*_evidence(), _evidence()[4]]))


@pytest.mark.parametrize(
    ("index", "key", "value"),
    [
        (2, "held_out_score", 0.5),
        (2, "baseline_sha256", _C),
        (3, "held_out_score", 0.4),
        (3, "run_id", "eval1"),
        (3, "receipt_id", "receipt1"),
        (3, "evaluator_id", "judge1"),
        (3, "measured_at", _NOW),
        (3, "baseline_sha256", _A),
        (3, "baseline_score", 0.75),
        (3, "candidate_sha256", _A),
        (4, "run_id", "eval1"),
        (4, "run_id", "eval2"),
        (4, "started_at", _LATER),
        (4, "model_sha256", _D),
    ],
)
def test_rehashed_but_unverified(index: int, key: str, value: object) -> None:
    items = _evidence()
    items[index][key] = value
    _bad(_chain(items))


def _leaves(obj: Any) -> list[tuple[Any, ...]]:
    if isinstance(obj, dict):
        return [(k, *p) for k, v in cast(Obj, obj).items() for p in _leaves(v)]
    if isinstance(obj, list):
        return [(i, *p) for i, v in enumerate(cast(list[Any], obj)) for p in _leaves(v)]
    return [()]


@pytest.mark.parametrize("obj", [_curve(), _rung(), _chain()])
def test_digest_covers_every_leaf(obj: Obj) -> None:
    digest = training_sha256(_parse(obj))
    for path in _leaves(obj):
        altered = deepcopy(obj)
        target: Any = altered
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = "changed"
        assert mission_sha256(altered) != digest, path
        if path[0] == "links" and path[2] == "evidence":
            _bad(altered)


def test_unvalidated_copy_cannot_publish_false_closure() -> None:
    doc = PromotionChainDocument.model_validate(_chain([]))
    forged = doc.model_copy(update={"loop_closed": True})
    with pytest.raises(ValidationError):
        canonical_training_bytes(forged)
    with pytest.raises(ValidationError):
        training_sha256(forged)


def test_gate_also_applies_to_direct_documents() -> None:
    with pytest.raises(ValidationError) as exc:
        ElasticInferMetricsDocument.model_validate(dict(_rung(), hardware_class=_CANARY))
    assert _CANARY not in str(exc.value)
    assert "api_token" in str(exc.value)


@pytest.mark.parametrize("index", range(5))
def test_valid_evidence_change_rebinds_suffix(index: int) -> None:
    original = _chain()
    items = _evidence()
    field = ["dataset_sha256", "config_sha256", "receipt_id", "receipt_id", "run_id"][index]
    items[index][field] = _D if index < 2 else "different"
    stale = deepcopy(original)
    stale["links"][index]["evidence"] = items[index]
    _bad(stale)
    rebound = _chain(items)
    for i in range(5):
        assert (original["links"][i]["sha256"] == rebound["links"][i]["sha256"]) is (i < index)
    assert training_sha256(_parse(original)) != training_sha256(_parse(rebound))


def _no_echo(error: ValueError, secret: str) -> None:
    for text in (str(error), repr(error), "".join(traceback.format_exception(error))):
        assert secret not in text


@pytest.mark.parametrize(
    "kind", [_CANARY, [_CANARY], {"tag": _CANARY}, None], ids=["str", "list", "dict", "null"]
)
def test_kind_never_echoed(kind: object) -> None:
    obj = _chain()
    doc = PromotionChainDocument.model_validate(obj)
    obj["links"][0]["evidence"]["kind"] = kind
    with pytest.raises(ValidationError) as link_error:
        PromotionLink.model_validate(obj["links"][0])
    with pytest.raises(ValidationError) as chain_error:
        PromotionChainDocument.model_validate(obj)
    link = doc.links[0]
    forged = link.model_copy(update={"evidence": link.evidence.model_copy(update={"kind": kind})})
    changed = doc.model_copy(update={"links": (forged, *doc.links[1:])})
    with pytest.raises(ValidationError) as publish_error:
        canonical_training_bytes(changed)
    for error in (link_error, chain_error, publish_error):
        _no_echo(error.value, _CANARY)
        assert "invalid evidence kind" in str(error.value)


@pytest.mark.parametrize(
    "name",
    [
        "tiny",
        "deepseek-ai/DeepSeek-V4.1-Flash",
        "Qwen/Qwen2.5-7B-Instruct",
        "a" * 128,
        "a/" + "b" * 126,
    ],
)
def test_base_model_names(name: str) -> None:
    doc = _parse(
        dict(_curve(), series=[dict(_series(), base_model=name, promotion={"decision": "pending"})])
    )
    assert isinstance(doc, TrainingCurveDocument)
    assert doc.series[0].base_model == name
    assert parse_training_document(canonical_training_bytes(doc)) == doc


@pytest.mark.parametrize(
    "name",
    [
        "",
        "..",
        "../m",
        "m/..",
        "a..b",
        "/m",
        "m/",
        "a/b/c",
        "a://b",
        "https://h/m",
        " org/m",
        "org/m ",
        "org/ m",
        "org/\tm",
        "org/m\n",
        "tiny\n",
        "org:model",
        "org/m@rev",
        "a" * 129,
        "a/" + "b" * 127,
    ],
)
def test_invalid_base_model_names(name: str) -> None:
    with pytest.raises(ValidationError):
        TrainingSeries.model_validate(
            dict(_series(), base_model=name, promotion={"decision": "pending"})
        )


@pytest.mark.parametrize(
    "name",
    [_CANARY + "/m", "org/" + _CANARY, "192.0.2.1/m", "nyx" + "-node/m"],
    ids=["org", "model", "ip", "host"],
)
def test_base_model_gate(name: str) -> None:
    obj = dict(
        _curve(), series=[dict(_series(), base_model=name, promotion={"decision": "pending"})]
    )
    # These pass the name grammar; the public gate must still reject them.
    TrainingSeries.model_validate(obj["series"][0])
    with pytest.raises(PublicLeakError) as gate:
        assert_public_safe(obj)
    with pytest.raises(ValidationError) as direct:
        TrainingCurveDocument.model_validate(obj)
    with pytest.raises(ValueError) as wire:
        _parse(obj)
    for error in (gate.value, direct.value, wire.value):
        _no_echo(error, name)
        _no_echo(error, _CANARY)


def test_base_model_split_canary() -> None:
    obj = dict(_curve(), series=[dict(_series(), arm=_CANARY[:2], base_model=_CANARY[2:])])
    with pytest.raises(PublicLeakError):
        assert_public_safe(obj)
    _bad(obj)


@pytest.mark.parametrize("key", ["run_id", "arm", "receipt_id", "evaluator_id", "hardware_class"])
def test_slash_only_for_base_model(key: str) -> None:
    value = "org/model"
    if key == "hardware_class":
        _bad(dict(_rung(), hardware_class=value))
    elif key == "evaluator_id":
        items = _evidence()
        items[2][key] = value
        _bad(_chain(items))
    else:
        series = _series()
        target = series["promotion"] if key == "receipt_id" else series
        target[key] = value
        _bad(dict(_curve(), series=[series]))


def test_nested_forgery_not_publishable() -> None:
    chain = PromotionChainDocument.model_validate(_chain())
    gain = chain.links[2]
    evidence = gain.evidence.model_copy(update={"held_out_score": 0.1})
    forged = gain.model_copy(update={"evidence": evidence})
    altered_chain = chain.model_copy(update={"links": (*chain.links[:2], forged, *chain.links[3:])})
    curve = TrainingCurveDocument.model_validate(_curve())
    series = curve.series[0]
    promotion = series.promotion.model_copy(update={"interval": (-0.25, 0.5)})
    altered_curve = curve.model_copy(
        update={"series": (series.model_copy(update={"promotion": promotion}),)}
    )
    for doc in (altered_chain, altered_curve):
        with pytest.raises(ValidationError):
            canonical_training_bytes(doc)
        with pytest.raises(ValidationError):
            training_sha256(doc)


def test_short_typed_canary_hidden() -> None:
    secret = "canary57"
    with pytest.raises(ValidationError) as error:
        TrainingPoint.model_validate({"step": secret})
    _no_echo(error.value, secret)


def test_sparse_wire_expands_over_canonical_limit() -> None:
    series = dict(
        _series(), points=[{"step": 0}], promotion={"decision": "pending"}, run_id="r" * 80
    )
    obj = dict(_curve(), series=[dict(series, seed=i) for i in range(2048)])
    raw = json.dumps(obj, separators=(",", ":")).encode()
    assert len(raw) < MAX_TRAINING_BYTES
    expanded = [TrainingSeries.model_validate(s).model_dump(mode="json") for s in obj["series"]]
    assert (
        len(json.dumps(dict(obj, series=expanded), separators=(",", ":")).encode())
        > MAX_TRAINING_BYTES
    )
    with pytest.raises(ValueError, match=r"^invalid public training document$"):
        parse_training_document(raw)


def test_wire_gate_before_reordering() -> None:
    # Adjacent pieces on the wire are reversed by the typed field order.
    series = {"arm": _CANARY[:2], "run_id": _CANARY[2:]}
    series.update({k: v for k, v in _series().items() if k not in series})
    obj = dict(_curve(), series=[series])
    assert_public_safe(TrainingCurveDocument.model_validate(obj))
    with pytest.raises(PublicLeakError):
        assert_public_safe(obj)
    _bad(obj)


@pytest.mark.parametrize(
    "raw",
    [
        b"{",
        b'{"key":0,"key":1}',
        json.dumps(dict(_rung(), gpu_count=False)),
        json.dumps(dict(_rung(), hardware_class=_CANARY)),
    ],
    ids=["json", "duplicate", "typed", "leak"],
)
def test_fixed_parser_error(raw: str | bytes) -> None:
    with pytest.raises(ValueError) as exc:
        parse_training_document(raw)
    assert type(exc.value) is ValueError
    assert str(exc.value) == "invalid public training document"
    assert exc.value.__context__ is None


def test_early_stopping_and_float_rounding() -> None:
    series = _series()
    series["points"][0]["held_out_score"] = 0.8
    series["points"][1]["held_out_score"] = 0.2
    series["promotion"].update(candidate_step=0, baseline_score=0.55)
    assert isinstance(_parse(dict(_curve(), series=[series])), TrainingCurveDocument)


@pytest.mark.parametrize("key", ["candidate_step", "baseline_score"])
def test_missing_checkpoint_evidence(key: str) -> None:
    obj = _curve()
    del obj["series"][0]["promotion"][key]
    _bad(obj)


@pytest.mark.parametrize("decision", ["promote", "pending", "reject"])
def test_checkpoint_consistency_when_supplied(decision: str) -> None:
    obj = _curve()
    series = obj["series"][0]
    claim = series["promotion"]
    claim.update(decision=decision, held_out_delta=0.25 + 0.9e-9)
    assert _parse(obj)
    for change in (
        dict(candidate_step=99),
        dict(candidate_step=True),
        dict(candidate_step=-1),
        dict(baseline_score=-0.1),
        dict(baseline_score=1.1),
        dict(held_out_delta=0.25 + 1.1e-9),
        dict(held_out_delta=0.25 - 1.1e-9),
    ):
        old = claim.copy()
        claim.update(change)
        _bad(obj)
        claim.update(old)
    del series["points"][1]["held_out_score"]
    _bad(obj)


def test_tolerance_cannot_turn_no_gain_into_promotion() -> None:
    obj = _curve()
    obj["series"][0]["promotion"].update(
        baseline_score=0.75, held_out_delta=1e-10, interval=[1e-10, 1e-9]
    )
    _bad(obj)


@pytest.mark.parametrize("loss", [-_MAX, -1.0, 0.0, _MAX])
def test_signed_loss(loss: float) -> None:
    obj = _curve()
    obj["series"][0]["points"][0]["train_loss"] = loss
    doc = _parse(obj)
    assert isinstance(doc, TrainingCurveDocument)
    assert doc.series[0].points[0].train_loss == loss


def test_rerun_remeasures_same_baseline_model() -> None:
    items = _evidence()
    items[3]["baseline_score"] = 0.501
    assert isinstance(_parse(_chain(items)), PromotionChainDocument)
    items[3]["held_out_score"] = 0.501
    _bad(_chain(items))
    items[3]["held_out_score"] = 0.75
    items[3]["baseline_sha256"] = _B
    _bad(_chain(items))
