"""Tests for swarmlab.rlvr.arm_matcher and scripts/match_ablation_arms.py."""

import copy
import difflib
import json
import os
import random
import subprocess
import sys
import time
import tracemalloc
from collections import Counter
from collections.abc import Callable
from contextlib import suppress
from fractions import Fraction
from itertools import chain, combinations, pairwise, product
from pathlib import Path
from typing import cast

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from swarmlab.rlvr import arm_matcher as m
from swarmlab.rlvr import distill as d
from swarmlab.rlvr.corpus_bridge import build_corpus

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/match_ablation_arms.py"
PACK = "cpu-perf-regression-v1"
Arms = dict[str, list[d.Row]]
FAKE_KEYS = ["sk" + "-" + "x" * 32, "AK" + "IA" + "Q7" * 8]


def make(name: str, arm: str, family: str = "ledger", tokens: int = 100) -> d.Row:
    """One enriched row in the shape ``build_ablation`` reads."""
    return {
        "rights_class": "open_weight_oss",
        "served_model": "qwen",
        "provider_model": "qwen",
        "provider_model_verified": True,
        "pack_id": PACK,
        "task_id": family,
        "problem_id": f"{PACK}:{family}",
        "problem_family": f"{PACK}:{family}",
        "repo_id": f"{PACK}:{family}",
        "harness_id": "sweep",
        "root_attempt_id": name,
        "attempt_id": name,
        "episode_id": name,
        "request_id": f"swr-{name}",
        "request_ids": [f"swr-{name}"],
        "witness_verified": arm == "swarmlab_verified",
        "token_count": tokens,
        "messages": [
            {"role": "user", "content": f"fix {family}"},
            {"role": "assistant", "reasoning_content": f"why {name}", "content": f"patch {name}"},
        ],
    }


def held(name: str) -> d.Row:
    row = make(name, "openfrontier", name)
    del row["pack_id"]
    scoped = f"oss-ticket-pack-v1:{name}"
    return dict(row, problem_id=scoped, problem_family=scoped, repo_id=scoped, harness_id=name)


REPO, HARNESS = [held("window")], [held("chunks")]


def pool(size: int = 4, families: tuple[str, ...] = ("ledger", "rolling")) -> Arms:
    return {
        arm: [
            make(f"{arm}-{family}-{i}", arm, family, 100 + 7 * i + a)
            for family in families
            for i in range(size)
        ]
        for a, arm in enumerate(m.ARM_FILES)
    }


def events_for(*groups: list[d.Row]) -> list[d.Row]:
    keys = ("served_model", "provider_model", "rights_class", "attempt_id", "episode_id")
    return [
        {"http": 200, "request_id": r["request_id"], **{k: r[k] for k in keys if k in r}}
        for rows in groups
        for r in rows
        if "request_id" in r
    ]


def run(arms: Arms, **options: object) -> m.MatchResult:
    call = cast(Callable[..., m.MatchResult], m.match_arms)
    events = events_for(*arms.values(), REPO, HARNESS)
    return call(arms, REPO, HARNESS, events, **options)


def short(report: d.Row) -> list[str]:
    return [found["family"] for found in report["infeasible_families"]]


def selected(report: d.Row) -> dict[str, int]:
    rows = {f["family"]: f["target_rows_per_arm"] for f in report["families"]}
    return {family: count for family, count in rows.items() if count}


def names(result: m.MatchResult) -> set[str]:
    return {r["attempt_id"] for rows in result.arms.values() for r in rows}


def write_source(path: Path, arms: Arms) -> tuple[Path, Path]:
    source = path / "in"
    source.mkdir(parents=True)
    files = {m.ARM_FILES[arm]: rows for arm, rows in arms.items()}
    files |= {"held_out_repo.jsonl": REPO, "held_out_harness.jsonl": HARNESS}
    for name, rows in files.items():
        (source / name).write_text("".join(json.dumps(r) + "\n" for r in rows))
    events = path / "events.jsonl"
    events.write_text("".join(json.dumps(e) + "\n" for e in events_for(*files.values())))
    return source, events


def test_match_is_accepted_by_build_ablation(tmp_path: Path) -> None:
    arms = pool(12)
    for i, row in enumerate(row for rows in arms.values() for row in rows):
        row["token_count"] = 100 + i * 37 % 61
    source, events = write_source(tmp_path, arms)
    report = m.match_files(source, events, tmp_path / "out", rows_per_family=5)
    assert report["exact_match"] and report["tolerance_achieved"] == 0
    for name in m.HELD_OUT_FILES:
        (tmp_path / "out" / name).write_bytes((source / name).read_bytes())
    manifest = d.build_ablation(tmp_path / "out", events, tmp_path / "built", "qwen")
    assert manifest["training_budget"] == report["arms"]["openfrontier"]["tokens"]
    assert manifest["splits"]["arm_openfrontier.jsonl"]["rows"] == 10


def test_rows_are_carried_through_unchanged() -> None:
    arms = pool()
    for rows in arms.values():
        for row in rows:
            row.update(provenance="sweep", receipt_id=f"r-{row['attempt_id']}")
    before = copy.deepcopy(arms)
    result = run(arms)
    assert arms == before
    for arm, rows in result.arms.items():
        assert len(rows) == 8 and all(row in before[arm] for row in rows)


def test_metadata_rows_from_corpus_bridge(tmp_path: Path) -> None:
    """The bridge writes IDs under ``metadata``. The missing fields are added by hand."""
    from test_corpus_bridge_and_promotion import (
        _make_trace_dict,
    )

    arms: Arms = {}
    for arm in m.ARM_FILES:
        traces = [
            _make_trace_dict(
                problem_id=f"{PACK}:ledger",
                attempt_id=f"{arm}-{i}",
                receipt_id=f"r-{arm}-{i}",
                patch_diff=f"--- a/x.py\n+++ b/x.py\n@@ -1 +1 @@\n-x=1\n+x={arm}{i}\n",
                witness_meta={
                    "security_acceptance": True,
                    "served_model": "qwen",
                    "provider_model": "qwen",
                    "rights_class": "open_weight_oss",
                },
            )
            for i in range(3)
        ]
        path = tmp_path / f"{arm}.jsonl"
        path.write_text("".join(json.dumps(t) + "\n" for t in traces))
        build_corpus(path, tmp_path / arm)
        arms[arm] = d.read_rows(tmp_path / arm / "sft_train.jsonl")
        assert arms[arm]
        for row in arms[arm]:
            assert "attempt_id" in row["metadata"] and "attempt_id" not in row
    assert all(set(run_rejections(arms, arm)) == {"rights_amber"} for arm in arms)
    for arm, rows in arms.items():
        for i, row in enumerate(rows):
            extra = make(row["metadata"]["attempt_id"], arm)
            extra["request_ids"].append(extra["request_id"] + "-2")
            for key in ("messages", "attempt_id", "pack_id", "task_id", "problem_id"):
                del extra[key]
            row["metadata"].update(extra, record_id=f"{arm}-{i}")
            for turn in row["messages"]:
                if turn["role"] == "assistant":
                    turn.update(reasoning_content=f"{arm} {i}", content=f"fix {arm} {i}")
    flat = [r["metadata"] for rows in arms.values() for r in rows]
    trusted = events_for(flat, REPO, HARNESS)
    trusted += [{**event, "request_id": event["request_id"] + "-2"} for event in trusted]
    result = m.match_arms(arms, REPO, HARNESS, trusted)
    assert min(len(rows) for rows in result.arms.values()) >= 1
    assert all(row in arms[arm] for arm, rows in result.arms.items() for row in rows)


def run_rejections(arms: Arms, arm: str) -> dict[str, int]:
    with pytest.raises(m.InfeasibleMatchError) as error:
        m.match_arms(arms, REPO, HARNESS, events_for(REPO, HARNESS))
    return error.value.report["rejected"][arm]


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (dict(request_id=None, request_ids=None), "missing_request_id"),
        (dict(attempt_id=None), "missing_attempt_id"),
        (dict(root_attempt_id=None), "missing_root_attempt_id"),
        (dict(request_ids=5), "invalid_id"),
        (dict(request_ids=["other"]), "invalid_id"),
        (dict(parent_attempt_id="unknown"), "invalid_id"),
        (dict(attempt_id="[REDACTED]"), "invalid_id"),
        (dict(lineage_attempt_ids={"a": "b"}), "invalid_id"),
        (dict(lineage_attempt_ids=["a", None]), "invalid_id"),
        (dict(provider_model_verified=False), "rights_amber"),
        (dict(served_model="claude-3"), "rights_red"),
        (dict(rights_class="closed_frontier_quarantined"), "rights_red"),
        (dict(problem_family=None), "missing_problem_family"),
        (dict(repo_id=None), "missing_repo_id"),
        (dict(harness_id=None), "missing_harness_id"),
        (dict(problem_id=None, task_id=None), "missing_problem_id"),
        (dict(token_count=None), "missing_token_count"),
        (dict(repo_id="github.com/"), "missing_repo_id"),
        (dict(task_id="another"), "invalid_problem_id"),
        (dict(token_count=True), "invalid_token_count"),
        (dict(token_count=0), "invalid_token_count"),
        (dict(token_count=m.MAX_ROW_TOKENS + 1), "invalid_token_count"),
        (dict(token_count_method="teacher_usage"), "wrong_tokenizer"),
        (dict(witness_verified=None), "missing_witness_verified"),
        (dict(witness_verified=False), "witness_label"),
        (dict(messages="text"), "invalid_messages"),
        (dict(messages=[{"role": "assistant", "content": " "}]), "invalid_messages"),
        (dict(messages=[{"role": "assistant", "content": "x"}]), "missing_reasoning"),
        (dict(note="sk" + "-" + "x" * 32), "sensitive_text"),
        (dict(note="\ud800"), "malformed_row"),
        (dict(metadata=[]), "malformed_row"),
        (dict(metadata={"token_count": 5}), "malformed_row"),
        (dict(split="val"), "validation_split"),
        (dict(metadata={"split": "Validation"}), "validation_split"),
        (dict(split="trian"), "non_training_split"),
        (dict(split=0), "non_training_split"),
        (dict(metadata={"split": "rlvr_negative"}), "non_training_split"),
        (dict(pack_id="[REDACTED]", problem_id="ledger"), "invalid_problem_id"),
        (
            dict(problem_family="window", pack_id=None, problem_id="ledger"),
            "held_out_problem_family",
        ),
        (dict(harness_id="chunks", task_id="other"), "invalid_problem_id"),
        (dict(metadata={"never_train": True}), "never_train"),
        (dict(harness_id=" CHUNKS "), "held_out_harness_id"),
        (dict(repo_id="oss-ticket-pack-v1:window"), "held_out_repo_id"),
        (dict(problem_family="oss-ticket-pack-v1:window"), "held_out_problem_family"),
        (
            dict(pack_id=None, task_id=None, problem_id="oss-ticket-pack-v2:window"),
            "held_out_problem_id",
        ),
        (dict(messages=HARNESS[0]["messages"]), "held_out_content"),
        (dict(episode_id="window"), "not_attested"),
    ],
)
def test_ineligible_rows_are_counted_and_never_used(change: d.Row, reason: str) -> None:
    arms = pool(3)
    bad = make("bad", "swarmlab_verified")
    trusted = events_for(*arms.values(), [bad], REPO, HARNESS)
    bad.update(change)
    arms["swarmlab_verified"].append(bad)
    result = m.match_arms(arms, REPO, HARNESS, trusted)
    assert result.report["rejected"]["swarmlab_verified"] == {reason: 1}
    assert bad not in result.arms["swarmlab_verified"]
    assert len(result.arms["swarmlab_verified"]) == 6


def test_rights_need_the_router_events_and_not_only_the_flag() -> None:
    arms = pool(2)
    with pytest.raises(m.InfeasibleMatchError) as error:
        m.match_arms(arms, REPO, HARNESS, events_for(REPO, HARNESS))
    assert error.value.report["rejected"]["openfrontier"] == {"not_attested": 4}


def test_reused_request_rejects_every_row_naming_it() -> None:
    arms = pool(3)
    first, second = arms["openfrontier"][0], arms["unverified_matched"][0]
    second.update(request_id=first["request_id"], request_ids=first["request_ids"])
    result = run(arms)
    for arm in ("openfrontier", "unverified_matched"):
        assert result.report["rejected"][arm] == {"request_id_reused": 1}
    assert names(result).isdisjoint({first["attempt_id"], second["attempt_id"]})


def test_transitive_links_form_one_group() -> None:
    """B links to C only through D and a row that is itself rejected."""
    arms = pool(1, ("ledger",))
    b, c, v = (arms[a][0] for a in m.ARM_FILES)
    bridge = make("bridge", "openfrontier")
    bridge.update(parent_attempt_id=b["attempt_id"], receipt_id="shared", token_count=0)
    arms["openfrontier"].append(bridge)
    c.update(receipt_id=" SHARED ", parent_attempt_id="gone")
    v["root_attempt_id"] = "gone"
    with pytest.raises(m.InfeasibleMatchError) as error:
        run(arms)
    report = error.value.report
    assert report["status"] == "infeasible" and short(report) == [f"{PACK}:ledger"]
    for i in range(2):
        for arm in arms:
            arms[arm].append(make(f"extra-{arm}-{i}", arm))
    result = run(arms)
    assert len(names(result) & {b["attempt_id"], c["attempt_id"], v["attempt_id"]}) <= 1


@pytest.mark.parametrize("through", ["held_out_row", "marked_row", "scoped_row", "marked_copy"])
def test_groups_that_reach_held_out_data_supply_nothing(through: str) -> None:
    arms = pool(3)
    victim = arms["openfrontier"][0]
    victim["parent_attempt_id"] = "window" if through == "held_out_row" else "link"
    if through != "held_out_row":
        link = make("link", "openfrontier")
        if through == "scoped_row":
            link.update(harness_id="chunks", served_model="claude")
        else:
            link = make("link", "openfrontier", "elsewhere")
            link["split"] = "held_out"
        if through == "marked_copy":
            victim["parent_attempt_id"] = None
            link["messages"] = [{**turn} for turn in victim["messages"]]
            del link["messages"][1]["reasoning_content"]
        arms["openfrontier"].append(link)
    result = run(arms)
    reason = "marked_held_out_content" if through == "marked_copy" else "held_out_link"
    assert result.report["rejected"]["openfrontier"][reason] == 1
    assert victim["attempt_id"] not in names(result)


def bridge_row(kind: str, victim: d.Row) -> d.Row:
    """A rejected row that ties ``victim`` to held-out data."""
    bridge = make("bridge", "openfrontier")
    bridge.update(parent_attempt_id=victim["attempt_id"], harness_id="chunks")
    if kind == "conflicting_problem":
        bridge["task_id"] = "different"
    elif kind == "conflicting_metadata":
        bridge["metadata"] = {"token_count": 20}
    elif kind == "scope_in_metadata":
        bridge.update(harness_id="sweep", metadata={"harness_id": "chunks"})
    elif kind == "conflicting_task_is_held_out":
        bridge.update(harness_id="sweep", problem_id="oss-ticket-pack-v1:chunks")
    elif kind == "family_alias":
        bridge.update(harness_id="sweep", pack_id="oss-ticket-pack-v2", problem_family="chunks")
    elif kind == "no_request_id":
        bridge.update(harness_id="sweep", parent_attempt_id="window")
        bridge.update(request_id=None, request_ids=None)
        bridge["messages"] = copy.deepcopy(victim["messages"])
        bridge["messages"][1]["reasoning_content"] = "another way"
    else:
        bridge.update(harness_id="sweep", parent_attempt_id="window", token_count=0)
        bridge["messages"] = copy.deepcopy(victim["messages"])
        if kind == "copy_in_metadata":
            bridge["metadata"] = {"messages": bridge["messages"]}
            bridge["messages"] = "unreadable"
        if kind == "partly_unreadable_copy":
            bridge["messages"] = [*victim["messages"], "not a message"]
    return bridge


@pytest.mark.parametrize(
    "kind",
    [
        "conflicting_problem",
        "conflicting_metadata",
        "scope_in_metadata",
        "conflicting_task_is_held_out",
        "family_alias",
        "no_request_id",
        "copy",
        "copy_in_metadata",
        "partly_unreadable_copy",
    ],
)
def test_rejected_rows_still_carry_held_out_links(kind: str) -> None:
    arms = pool(1, ("ledger",))
    run(arms)
    arms["openfrontier"].append(bridge_row(kind, arms["openfrontier"][0]))
    with pytest.raises(m.InfeasibleMatchError) as error:
        run(arms)
    rejected = error.value.report["rejected"]["openfrontier"]
    assert rejected.pop("held_out_link") == 1 and sum(rejected.values()) == 1
    assert short(error.value.report) == [f"{PACK}:ledger"]


def tool_only(row: d.Row, name: str = "foo") -> None:
    row["messages"][1] = {"role": "assistant", "content": "", "tool_calls": [{"name": name}]}


CONVERSATIONS = ["messages", "prompt", "chosen", "rejected"]


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("copy_in_metadata", [False, True])
@pytest.mark.parametrize("copied_as", CONVERSATIONS)
@pytest.mark.parametrize("noise_as", CONVERSATIONS)
def test_unrelated_text_cannot_hide_a_tool_only_copy(
    reverse: bool, copy_in_metadata: bool, copied_as: str, noise_as: str
) -> None:
    """The bridge copies one side's tool-only reply and names the other side as parent."""
    if not copy_in_metadata and copied_as == noise_as:
        noise_as = CONVERSATIONS[CONVERSATIONS.index(copied_as) - 1]
    arms = pool(1, ("ledger",))
    victim, held_out = arms["openfrontier"][0], copy.deepcopy(REPO[0])
    said, linked = (held_out, victim) if reverse else (victim, held_out)
    tool_only(said)
    trusted = events_for(*arms.values(), REPO, HARNESS)
    m.match_arms(arms, [held_out], HARNESS, trusted)
    bridge = make("bridge", "openfrontier")
    bridge.update(parent_attempt_id=linked["attempt_id"], token_count=0)
    noise = bridge.pop("messages")
    copied = [dict(role="user", content="other"), said["messages"][1]]
    bridge[noise_as] = noise
    if copy_in_metadata:
        bridge["metadata"] = {copied_as: copied}
    else:
        bridge[copied_as] = copied
    arms["openfrontier"].append(bridge)
    with pytest.raises(m.InfeasibleMatchError) as error:
        m.match_arms(arms, [held_out], HARNESS, trusted)
    assert error.value.report["rejected"]["openfrontier"]["held_out_link"] == 1


@pytest.mark.parametrize("extra", ["other_call_elsewhere", "other_call_after", "text_in_turn"])
def test_a_changed_tool_only_copy_is_still_a_copy(extra: str) -> None:
    arms = pool(1, ("ledger",))
    victim = arms["openfrontier"][0]
    tool_only(victim)
    run(arms)
    bridge = make("bridge", "openfrontier")
    bridge.update(parent_attempt_id="window", token_count=0)
    other = make("other", "openfrontier")
    tool_only(other, "bar")
    bridge["messages"] = copy.deepcopy(victim["messages"])
    if extra == "other_call_elsewhere":
        bridge["metadata"] = {"messages": other["messages"]}
    elif extra == "other_call_after":
        bridge["messages"].append(other["messages"][1])
    else:
        bridge["messages"][1]["content"] = "calling a tool"
    arms["openfrontier"].append(bridge)
    with pytest.raises(m.InfeasibleMatchError) as error:
        run(arms)
    assert error.value.report["rejected"]["openfrontier"]["held_out_link"] == 1


def events_for_all(rows: list[d.Row]) -> list[d.Row]:
    """Attest every listed request, not only the first."""
    return [
        {**event, "request_id": request}
        for row, event in zip(rows, events_for(rows), strict=True)
        for request in row["request_ids"]
    ]


def call_turn(*calls: str) -> d.Row:
    return dict(role="assistant", content="", tool_calls=[{"name": call} for call in calls])


def assert_firewalled(
    arms: Arms, held_out: list[d.Row], bridge: d.Row, extra: list[d.Row], case: object
) -> None:
    """The pool matches without the bridge. With it, the only B row must be unusable."""
    everyone = [row for rows in arms.values() for row in rows]
    trusted = events_for_all([*everyone, *held_out, *HARNESS])
    m.match_arms(arms, held_out, HARNESS, trusted, tolerance=Fraction(0))
    poisoned = {**arms, "openfrontier": [*arms["openfrontier"], bridge]}
    try:
        result = m.match_arms(poisoned, held_out, HARNESS, trusted + extra, tolerance=Fraction(0))
    except m.InfeasibleMatchError as exc:
        assert exc.report["eligible_rows"]["openfrontier"] == 0, (case, exc.report["rejected"])
        assert exc.report["rejected"]["openfrontier"]["held_out_link"] >= 1, case
    else:
        pytest.fail(f"a held-out copy was trained: {case} {result.report['rejected']}")


def endpoints(reverse: bool) -> tuple[Arms, d.Row, d.Row, d.Row]:
    """Return the arms, the held-out row, the copied row and the row the bridge names."""
    arms = pool(1, ("ledger",))
    for rows in arms.values():
        rows[0]["token_count"] = 100
    held_out, trained = copy.deepcopy(REPO[0]), arms["openfrontier"][0]
    return (arms, held_out, *((held_out, trained) if reverse else (trained, held_out)))


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("moved", [(), ("messages",), ("chosen",), ("messages", "chosen")])
@pytest.mark.parametrize("calls", [("foo", "bar"), ("foo", "foo")])
def test_a_multi_call_copy_split_over_both_parts_is_found(
    reverse: bool, moved: tuple[str, ...], calls: tuple[str, str]
) -> None:
    arms, held_out, copied, named = endpoints(reverse)
    copied["messages"][1], copied["chosen"] = call_turn(calls[0]), [call_turn(calls[1])]
    copied["request_ids"].append("swr-second")
    bridge = make("bridge", "openfrontier")
    bridge.update(parent_attempt_id=named["attempt_id"], token_count=0)
    bridge["messages"] = [dict(role="user", content="other"), call_turn(calls[0])]
    bridge["chosen"] = [call_turn(calls[1])]
    bridge["metadata"] = {key: bridge.pop(key) for key in moved}
    assert d._answers(d._assistants(d._fields(bridge))) == d._answers(d._assistants(copied))
    assert_firewalled(arms, [held_out], bridge, [], moved)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("fate", ["early", "unattested", "only_linked"])
def test_a_copy_is_found_however_late_its_row_is_rejected(reverse: bool, fate: str) -> None:
    arms, held_out, copied, named = endpoints(reverse)
    copied["messages"][1] = call_turn("foo")
    bridge = make("bridge", "openfrontier")
    bridge.update(parent_attempt_id=named["attempt_id"], chosen=[call_turn("foo")])
    if fate == "early":
        bridge["token_count"] = 0
    if fate == "only_linked":
        bridge["request_ids"].append("swr-more")
    assert_firewalled(arms, [held_out], bridge, events_for_all([bridge]), fate)


# What gets a bridge rejected: before, during or after attestation, or only by its link.
FATES: list[d.Row] = [
    {},
    dict(token_count=0),
    dict(token_count=None),
    dict(served_model="claude"),
    dict(provider_model_verified=False),
    dict(request_id=None, request_ids=None),
    dict(request_ids=["swr-unattested"], request_id=None),
    dict(attempt_id=None),
    dict(task_id="other"),
    dict(metadata=[]),
    dict(note=FAKE_KEYS[0]),
    dict(split="trian"),
    dict(split="val"),
    dict(split="train"),
    dict(never_train=True),
    dict(problem_family=None),
    dict(token_count_method="teacher_usage"),
]
LINKS = ["parent_attempt_id", "root_attempt_id", "episode_id", "split_key", "lineage_attempt_ids"]


ODD_ROLES = ["other", "Assistant", "user", "tool", "model", None, 7]


def random_turn(rng: random.Random, tag: str) -> d.Row:
    calls = [
        {"id": tag, "function": {"name": "edit", "arguments": {"tag": tag, "n": n}}}
        for n in range(rng.randint(1, 3))
    ]
    kind = rng.choice(["text", "parts", "calls", "both"])
    turn: d.Row = dict(role="assistant", content=f"Reply {tag}")
    if kind == "parts":
        turn["content"] = [dict(type="text", text="Reply"), dict(type="text", text=tag)]
    if kind in ("calls", "both"):
        turn["tool_calls"] = calls
    if kind == "calls":
        turn["content"] = rng.choice(["", None])
    return turn


def random_bridge(rng: random.Random, copied: d.Row, named: d.Row) -> d.Row:
    """Copy the replies of ``copied`` into random places and link the row to ``named``."""
    bridge = make("bridge", "openfrontier")
    del bridge["messages"]
    parts: list[d.Row] = [bridge, {}]
    turns: list[d.Row] = [
        copy.deepcopy(turn)
        for key in CONVERSATIONS
        for turn in copied.get(key, [])
        if turn["role"] == "assistant"
    ]
    for turn in turns:
        for call in turn.get("tool_calls", []):
            call["id"] = "new"
    turns += [random_turn(rng, f"noise{n}") for n in range(rng.randint(0, 3))]
    turns += [dict(random_turn(rng, "aside"), role=rng.choice(ODD_ROLES)) for _ in range(2)]
    if rng.random() < 0.7:
        rng.shuffle(turns)
    for turn in turns:
        chat = rng.choice(parts).setdefault(rng.choice(CONVERSATIONS), [])
        if rng.random() < 0.5:
            chat.append(dict(role="user", content="unrelated"))
        chat.append(turn)
    if rng.random() < 0.3:
        rng.choice(parts)[rng.choice(CONVERSATIONS)] = rng.choice(["unreadable", None, 5, []])
    bridge["request_ids"] = [f"swr-bridge{n}" for n in range(9)]
    bridge["request_id"] = bridge["request_ids"][0]
    fate = rng.choice(FATES)
    bridge.update(fate)
    link = rng.choice(LINKS)
    value = named["attempt_id"]
    target = bridge if isinstance(fate.get("metadata"), list) else rng.choice(parts)
    target[link] = ["elsewhere", value] if link == "lineage_attempt_ids" else value
    if parts[1] and "metadata" not in fate:
        bridge["metadata"] = parts[1]
    return bridge


def said(row: d.Row) -> list[d.Row]:
    return [turn for part in m._parts(row) for key in CONVERSATIONS for turn in turns_of(part, key)]


def copied_turns(row: d.Row) -> int:
    return sum("copied" in json.dumps(turn) for turn in said(row))


def turns_of(part: d.Row, key: str) -> list[d.Row]:
    chat = part.get(key)
    return cast(list[d.Row], chat) if isinstance(chat, list) else []


@pytest.mark.parametrize("reverse", [False, True])
def test_no_random_bridge_carries_a_held_out_copy_into_training(reverse: bool) -> None:
    """Fields, order, noise, link and rejection reason vary. The seed is fixed."""
    rng = random.Random(20261224)
    tried = 0
    for _ in range(600):
        arms, held_out, copied, named = endpoints(reverse)
        del copied["messages"][1]
        for n in range(rng.randint(1, 4)):
            chat = copied.setdefault(rng.choice(CONVERSATIONS), [])
            chat.append(random_turn(rng, f"copied{n}"))
            if rng.random() < 0.3:
                chat.append(dict(random_turn(rng, f"extra{n}"), role=rng.choice(ODD_ROLES)))
        copied["request_ids"] = [f"{copied['request_id']}{n}" for n in range(4)]
        copied["request_id"] = copied["request_ids"][0]
        bridge = random_bridge(rng, copied, named)
        if copied_turns(bridge) < copied_turns(copied):
            continue  # The unreadable field replaced a part of the copy.
        tried += 1
        extra = events_for_all([bridge]) if bridge.get("request_ids") else []
        # The router recorded the bridge's own identity. Events naming a linked episode would
        # unsettle the linked row too, and hide a gap in the firewall.
        own = dict(attempt_id="bridge", episode_id="bridge")
        extra = [{**e, **own} for e in extra if e["request_id"] != "swr-unattested"]
        assert_firewalled(arms, [held_out], bridge, extra, (tried, bridge))
    assert tried >= 400


def builder_answers(row: d.Row) -> set[str]:
    """Return what the real builder hashes, for each way to settle conflicting parts."""
    meta = row.get("metadata")
    parts: list[d.Row] = [row, cast(d.Row, meta) if isinstance(meta, dict) else {}]
    found: set[str] = set()
    for order in product((0, 1), repeat=len(CONVERSATIONS)):
        data: d.Row = {}
        for key, first in zip(CONVERSATIONS, order, strict=True):
            for part in (parts[1 - first], parts[first]):
                if key in part:
                    data[key] = part[key]
        with suppress(ValueError):
            found |= d._answers(d._assistants(data))
    return found


def scattered(rng: random.Random, turns: list[d.Row], name: str) -> d.Row:
    """Put the turns in order into random fields, among extra messages of any role."""
    row = make(name, "openfrontier", name)
    del row["messages"]
    parts: list[d.Row] = [row, {}]
    fields = sorted(rng.sample(range(4), rng.randint(1, min(4, len(turns)))))
    cuts = sorted(rng.sample(range(1, len(turns)), len(fields) - 1))
    for field, start, stop in zip(fields, [0, *cuts], [*cuts, len(turns)], strict=True):
        chat: list[object] = []
        for turn in turns[start:stop]:
            for _ in range(rng.randint(0, 2)):
                chat.append(dict(random_turn(rng, name), role=rng.choice(ODD_ROLES)))
            chat.append(copy.deepcopy(turn))
        rng.choice(parts)[CONVERSATIONS[field]] = chat
    if rng.random() < 0.3:
        # A conflicting copy of one field. The builder would refuse the row.
        key = CONVERSATIONS[fields[0]]
        for part in parts:
            part.setdefault(key, [random_turn(rng, f"conflict {name}")])
    fate = rng.choice(FATES)
    row.update(fate)
    if fate.get("request_ids"):
        # A shared request would link the rows by itself and hide a gap.
        row["request_ids"] = [f"swr-unattested-{name}"]
    if "metadata" not in fate:
        row["metadata"] = parts[1]
    return row


def test_the_firewall_joins_whatever_the_builder_would_call_one_answer() -> None:
    """Roles, extra messages, placement, conflicts and rejection reasons vary."""
    rng = random.Random(20261225)
    shared = spelled = 0
    for case in range(3000):
        turns = [random_turn(rng, f"turn{n}") for n in range(rng.randint(1, 4))]
        rows = [scattered(rng, turns, name) for name in ("one", "two")]
        calls = [call for turn in turns for call in d._tool_calls(turn)]
        if calls and not any(map(d._answer, turns)) and rng.random() < 0.5:
            # To the builder, text that spells out the calls is the same answer.
            literal = d._json(["tool_calls", calls])
            rows[1] = scattered(rng, [dict(role="assistant", content=literal)], "two")
            spelled += 1
        groups = m._firewall_groups(rows)
        assert len(set(groups.by_id)) == 2
        linked = len(set(groups.full)) == 1
        if builder_answers(rows[0]) & builder_answers(rows[1]):
            shared += 1
            assert linked, (case, rows)
    assert shared > 2000 and spelled > 100


def test_rows_that_say_different_things_stay_apart() -> None:
    rng = random.Random(3)
    for _ in range(300):
        rows = [scattered(rng, [random_turn(rng, name)], name) for name in ("one", "two")]
        assert len(set(m._firewall_groups(rows).full)) == 2, rows


@pytest.mark.parametrize("bridged", [False, True])
def test_messages_of_other_roles_cannot_hide_a_copy(bridged: bool) -> None:
    arms, held_out, trained, _ = endpoints(False)
    bridge = make("bridge", "openfrontier")
    bridge.update(parent_attempt_id=held_out["attempt_id"], token_count=0)
    for n, row in enumerate((trained, bridge if bridged else held_out)):
        extra = dict(call_turn(f"aside {n}"), role="other")
        row["messages"] = [dict(role="user", content=f"ask {n}"), call_turn("fix"), extra]
    trusted = events_for_all([*(r for rows in arms.values() for r in rows), held_out, *HARNESS])
    if bridged:
        arms["openfrontier"].append(bridge)
    with pytest.raises(m.InfeasibleMatchError) as error:
        m.match_arms(arms, [held_out], HARNESS, trusted)
    assert error.value.report["rejected"]["openfrontier"]["held_out_link"] == 1


EDIT: d.Row = dict(path="src/a.py", old_text="return n", new_text="return n + 1")
DIFF = "diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-n\n+n + 1\n"


ENVELOPE = "*** Begin Patch\n*** Update File: a.py\n@@\n-n\n+n + 1\n*** End Patch"


def twice(call: d.Row) -> tuple[d.Row, d.Row]:
    return call, call


SAME_EDITS: list[tuple[d.Row, d.Row]] = [
    (dict(name="edit_file", arguments=EDIT), dict(name="edit_file", arguments=EDIT)),
    (
        dict(name="edit_file", arguments=EDIT),
        dict(name="edit_file", arguments=json.dumps(dict(EDIT, replace_all=False), indent=1)),
    ),
    (
        dict(name="edit_file", arguments=EDIT),
        dict(
            name="Edit_File", arguments=dict(EDIT, path="./src//a.py", new_text="return n + 1 \r\n")
        ),
    ),
    (
        dict(name="write_file", arguments=dict(path="a.py", content="x = 1\n")),
        dict(name="fs__write_file", input=dict(path="/work/repo/a.py", content="x = 1")),
    ),
    twice(dict(name="write_file", arguments=dict(file="a", body="b"))),
    (
        dict(name="submit_patch", arguments=dict(patch_diff=DIFF, nonce="1")),
        dict(name="apply_patch", arguments=DIFF.replace("@@\n", "@@ def f():\n")),
    ),
    (
        dict(name="submit_patch", arguments=dict(patch_diff=DIFF)),
        dict(
            name="submit", arguments=dict(diff=DIFF.replace("---", "index 1a..2b 100644\n---", 1))
        ),
    ),
    twice(dict(name="finish", arguments=dict(summary=DIFF))),
    twice(dict(name="submit", arguments=dict(patch_text=DIFF))),
    twice(dict(name="submit", arguments=DIFF)),
    twice(dict(name="shell", arguments=dict(command=["apply", ENVELOPE]))),
    (
        dict(name="finish", arguments=dict(summary=f"Fixed it:\n```diff\n{DIFF}```\n- tested")),
        dict(name="bash", arguments=dict(cmd=f"git apply <<'EOF'\n{DIFF}EOF\nls")),
    ),
    (
        dict(name="finish", arguments=dict(summary=DIFF)),
        dict(name="finish", arguments=dict(summary=DIFF + DIFF.replace("a.py", "b.py"))),
    ),
    (
        dict(name="finish", arguments=dict(summary=DIFF.replace("a.py", "c.py") + DIFF)),
        dict(name="finish", arguments=dict(summary=DIFF.replace("a.py", "b.py") + DIFF)),
    ),
    twice(dict(name="submit", arguments=dict(headers=DIFF[:44], body=DIFF[44:]))),
    (
        dict(name="submit", arguments=DIFF.splitlines()),
        dict(name="finish", arguments=dict(summary=DIFF)),
    ),
    (
        dict(name="replace", arguments=EDIT),
        dict(name="finish", arguments=dict(summary=f"I made this call: {json.dumps(EDIT)}.")),
    ),
    (
        dict(name="submit_patch", arguments=dict(patch_diff="@@ -1 +1 @@ f\n-n\n+m")),
        dict(name="apply_patch", arguments="@@ -1 +1 @@\n-n\n+m\n"),
    ),
]
PROSE = "Fixed count():\n- return n\n+ return n + 1\n--- done ---\n@@ see a.py @@"
OTHER_CALLS: list[tuple[d.Row, d.Row]] = [
    twice(dict(name="finish", arguments=dict(summary=PROSE))),
    twice(dict(name="bash", arguments=dict(cmd="grep -n '^@@ -1 +1 @@' a.patch"))),
    twice(dict(name="finish", arguments=dict(summary="--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n"))),
    twice(dict(name="finish", arguments=dict(summary="--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n n\n"))),
    (
        dict(name="finish", arguments=dict(summary=DIFF)),
        dict(name="finish", arguments=dict(summary=DIFF.replace("+n + 1", "+n + 2"))),
    ),
    twice(dict(name="read_file", arguments=dict(path="a.py"))),
    twice(dict(name="search", arguments=dict(pattern="diff"))),
    twice(dict(name="bash", arguments=dict(cmd="sed -i s/a/b/ a.py"))),
    twice(dict(name="dispatch", arguments=dict(diff="none"))),
    (
        dict(name="edit_file", arguments=EDIT),
        dict(name="edit_file", arguments=dict(EDIT, new_text="return n + 2")),
    ),
    (
        dict(name="edit_file", arguments=EDIT),
        dict(name="edit_file", arguments=dict(EDIT, path="src/b.py")),
    ),
]


def trajectory(row: d.Row, call: d.Row) -> None:
    """A normal completed episode: look, act, finish, each with a tool result."""
    name = row["attempt_id"]
    turns: list[d.Row] = [row["messages"][0]]
    steps: list[d.Row] = [
        dict(name="bash", arguments=dict(cmd=f"ls {name}")),
        call,
        dict(name="finish", arguments=dict(summary="done")),
    ]
    for n, step in enumerate(steps):
        body = {"id": f"{name}-{n}", "type": "function", "function": copy.deepcopy(step)}
        turns.append(dict(role="assistant", content="", tool_calls=[body]))
        turns[-1]["reasoning_content"] = f"{name} step {n}"
        turns.append(dict(role="tool", tool_call_id=f"{name}-{n}", content="ok"))
    row["messages"] = turns
    row["request_ids"] = [row["request_id"], f"{name}-2", f"{name}-3"]


@pytest.mark.parametrize(
    ("calls", "same"), [(c, True) for c in SAME_EDITS] + [(c, False) for c in OTHER_CALLS]
)
@pytest.mark.parametrize("between_arms", [False, True])
def test_a_copied_solution_edit_is_a_copy(
    calls: tuple[d.Row, d.Row], same: bool, between_arms: bool
) -> None:
    arms, held_out, trained, _ = endpoints(False)
    other = arms["swarmlab_verified"][0] if between_arms else held_out
    trajectory(trained, calls[0])
    trajectory(other, calls[1])
    trusted = events_for_all([*(r for rows in arms.values() for r in rows), held_out, *HARNESS])
    if not same:
        m.match_arms(arms, [held_out], HARNESS, trusted, tolerance=Fraction(0))
        return
    with pytest.raises(m.InfeasibleMatchError) as error:
        m.match_arms(arms, [held_out], HARNESS, trusted, tolerance=Fraction(0))
    held_out_counts = firewall_counts(0) if between_arms else firewall_counts(1, edits=1)
    assert error.value.report["firewall"] == held_out_counts
    rows_tied = error.value.report["families"][0]["rows_tied_by_edits"]
    assert rows_tied == (2 if between_arms else 0)
    with pytest.raises(ValueError, match="solution edit" if between_arms else "held-out data"):
        m.verify_match(arms, [held_out], HARNESS)


NOISE = ['See "this" one:', "It's {done} [1], ok", 'Say "hi', "a[i] = {k: v}", "~ `x` \\n ~", ""]


def fenced(rng: random.Random, text: str) -> str:
    """Fence a text with a mark that the text itself does not use."""
    mark = next(m for m in ("```", "~~~", "`````", "~~~~~", "`" * 9, "~" * 9) if m not in text)
    pad = rng.choice(["", "", "  "])
    lines = [mark + rng.choice(["", "diff", "json", " text"]), *text.split("\n"), mark]
    return "\n".join(pad + line for line in lines)


def split_up(rng: random.Random, text: str, tag: str) -> object:
    """Split a text over one object or list, with or without unrelated strings around it."""
    lines = text.split("\n")
    cut = rng.randint(1, max(1, len(lines) - 1))
    parts = ["\n".join(lines[:cut]), "\n".join(lines[cut:])]
    if len(lines) == 1:
        cut = rng.randint(1, len(text) - 1)
        parts = [text[:cut], text[cut:]]
    elif rng.random() < 0.5:
        parts = [f"note {tag}", *parts, f"end {tag}"]
    if rng.random() < 0.5:
        return parts
    return {f"{n}{rng.choice('xyz')}": part for n, part in enumerate(parts)}


def wrapped(rng: random.Random, text: str, tag: str, steps: int) -> object:
    """Encode a text again and again. The last step may leave an object or a list."""
    value: object = text
    for _ in range(steps):
        if not isinstance(value, str):
            value = json.dumps(value, indent=rng.choice([None, 1]))
        kind = rng.choice(["literal", "object", "list", "fence", "prose", "split", "action"])
        if kind == "literal":
            value = json.dumps(value, ensure_ascii=rng.random() < 0.5)
        elif kind == "object":
            value = {"id": tag, "n": 1, "deep": {rng.choice(["text", "patch_text", "x"]): value}}
        elif kind == "list":
            value = [tag, None, [value]]
        elif kind == "fence":
            value = fenced(rng, value)
        elif kind == "prose":
            value = f"{rng.choice(NOISE)} {tag}\n{value}\n{rng.choice(NOISE)}"
        elif kind == "split":
            value = split_up(rng, value, tag)
        else:
            value = {"tool": "finish", "args": {"summary": value}}
    return value


PLACES = ["content", "part", "parts", "reasoning_content", "arguments", "argument", "legacy"]


def hold(rng: random.Random, row: d.Row, value: object, tag: str) -> str:
    """Add an assistant turn that holds the value somewhere, and name the place."""
    place = rng.choice(PLACES)
    text = value if isinstance(value, str) else json.dumps(value)
    turn: d.Row = dict(role="assistant", content=f"turn of {tag}", reasoning_content=f"why {tag}")
    if place == "content":
        turn["content"] = text
    elif place == "part":
        turn["content"] = [dict(type="text", text=tag), dict(type="text", text=text)]
    elif place == "parts":
        cut = rng.randint(1, len(text) - 1)
        turn["content"] = [dict(type="text", text=text[:cut]), dict(type="text", text=text[cut:])]
    elif place == "reasoning_content":
        turn[place] = text
    else:
        given: object = {"summary": value} if place == "argument" else value
        if rng.random() < 0.5:
            given = json.dumps(given)
        body: d.Row = dict(name=rng.choice(["finish", "submit", "note"]), arguments=given)
        turn |= (
            {"function_call": body} if place == "legacy" else {"tool_calls": [{"function": body}]}
        )
    row["messages"].insert(rng.randint(1, len(row["messages"])), turn)
    row["request_ids"].append(f"{row['request_id']}-held")
    return place


def random_patch(rng: random.Random, tag: str) -> str:
    """A real unified diff of one or two files, made by difflib."""
    text = ""
    for n in range(rng.randint(1, 2)):
        old = [f'{word} = "{tag}\\n"\t# {{{i}}}\n' for i, word in enumerate(["a", "b", "c", "d"])]
        new = [*old[: rng.randint(1, 3)], f"new_{tag} = ['{n}', \"q\"]\n", *old[2:]]
        name = f"src/{tag}{n}.py"
        text += "".join(difflib.unified_diff(old, new, f"a/{name}", f"b/{name}"))
    return text


@pytest.mark.parametrize("between_arms", [False, True])
def test_no_wrapping_hides_a_patch(between_arms: bool) -> None:
    """Any chain of encodings, anywhere in an assistant turn. The seed is fixed."""
    rng = random.Random(20261226)
    places: Counter[str] = Counter()
    for case in range(400):
        arms, held_out, trained, _ = endpoints(False)
        other = arms["swarmlab_verified"][0] if between_arms else held_out
        everyone = [*(row for rows in arms.values() for row in rows), held_out]
        same = case % 4 != 0
        patch = random_patch(rng, f"p{case}")
        steps = rng.randint(0, 6)
        seed = rng.random()
        for row in (trained, other):
            # Unrelated rows get the same wrapping around another patch.
            text = patch if same or row is trained else patch.replace(f"p{case}", f"q{case}")
            inner = rng if same else random.Random(seed)
            places[
                hold(inner, row, wrapped(inner, text, row["attempt_id"], steps), row["attempt_id"])
            ] += 1
        trusted = events_for_all([*everyone, *HARNESS])
        if not same:
            m.match_arms(arms, [held_out], HARNESS, trusted, tolerance=Fraction(0))
            continue
        with pytest.raises(m.InfeasibleMatchError) as error:
            m.match_arms(arms, [held_out], HARNESS, trusted, tolerance=Fraction(0))
        report = error.value.report
        found = report["shared_between_arms" if between_arms else "firewall"]
        assert found["rows_tied_by_edits" if between_arms else "linked_by_edits"], (case, everyone)
    assert set(places) == set(PLACES)


@pytest.mark.parametrize("between_arms", [False, True])
def test_a_wrapped_answer_is_the_same_answer(between_arms: bool) -> None:
    answer = "The fix is to\nreturn n + 1"
    wrappings = [
        json.dumps(answer),
        json.dumps({"answer": answer}),
        f"```\n{answer}\n```",
        "```json\n" + json.dumps([json.dumps({"summary": f"```text\n{answer}\n```"})]) + "\n```",
    ]
    for wrapping in wrappings:
        arms, held_out, trained, _ = endpoints(False)
        other = arms["swarmlab_verified"][0] if between_arms else held_out
        trained["messages"][1]["content"] = answer
        other["messages"][1]["content"] = wrapping
        everyone = [*(row for rows in arms.values() for row in rows), held_out]
        with pytest.raises(m.InfeasibleMatchError):
            m.match_arms(arms, [held_out], HARNESS, events_for_all([*everyone, *HARNESS]))
        other["messages"][1]["content"] = wrapping.replace("n + 1", "n + 2")
        m.match_arms(arms, [held_out], HARNESS, events_for_all([*everyone, *HARNESS]))


@pytest.mark.parametrize("limit", ["depth", "size", "nesting"])
@pytest.mark.parametrize("by_reply", [False, True])
def test_a_row_past_a_decoding_limit_is_refused_and_counted(
    monkeypatch: pytest.MonkeyPatch, limit: str, by_reply: bool
) -> None:
    text = "[" * 200_000 if limit == "nesting" else json.dumps(json.dumps(json.dumps(DIFF * 9)))
    if limit == "depth":
        monkeypatch.setattr(m, "_MAX_DECODE_DEPTH", 2)
    if limit == "size":
        monkeypatch.setattr(m, "_MAX_DECODED_CHARS", 1_000)
    arms = pool(4, ("ledger",))
    heavy, peer, copied = arms["openfrontier"][:3]
    heavy["messages"][1]["reasoning_content"] = text
    if by_reply:
        peer["messages"][1]["content"] = heavy["messages"][1]["content"]
    else:
        peer["parent_attempt_id"] = heavy["attempt_id"]
    result = run(arms)
    # What it holds is unknown, so a row linked to it is held back as well. No held-out data
    # reached either one, and the report must not say so.
    rejected = {"decode_limit": 1, "decode_limit_link": 1}
    assert result.report["rejected"]["openfrontier"] == rejected
    assert not any(result.report["firewall"].values())
    assert not any(result.report["shared_between_arms"].values())
    assert names(result).isdisjoint({heavy["attempt_id"], peer["attempt_id"]})
    # A real held-out copy in the same pool is counted on its own.
    copied["messages"][1]["content"] = REPO[0]["messages"][1]["content"]
    report = run(arms).report
    assert report["rejected"]["openfrontier"] == {**rejected, "held_out_link": 1}
    assert report["firewall"] == firewall_counts(1, text=1)
    # Linked to held-out data, it could hold a copy of any row.
    heavy["root_attempt_id"] = "window"
    with pytest.raises(ValueError, match="decode_limit: a row linked to held-out data"):
        run(arms)
    held_out = copy.deepcopy(REPO[0])
    held_out["messages"][1]["reasoning_content"] = text
    clean = pool(1, ("ledger",))
    trusted = events_for(*clean.values(), [held_out], HARNESS)
    with pytest.raises(ValueError, match="unusable held-out rows: decode_limit"):
        m.match_arms(clean, [held_out], HARNESS, trusted)
    bad = {**clean, "openfrontier": [heavy]}
    with pytest.raises(ValueError):
        m.verify_match(bad, REPO, HARNESS)


def test_decoding_hostile_text_is_bounded() -> None:
    texts = ['{"a":' * 90_000, '"\\' * 200_000, "```a\n" * 100_000, '[1,"' * 150_000, "{" * 400_000]
    texts += [
        "```\n" * 100_000,
        '{"a": "\\n", ' * 50_000,
        json.dumps(["x\n"] * 100_000),
        "@@\n" * 200_000,
        "```a\n" * 2000 + "\n" * 200_000,
        '{"a":' * 50 + '"x"' + ',"a":1}' * 50,
    ]
    for text in texts:
        started = time.monotonic()
        m._decoded(dict(messages=[dict(role="assistant", content=text)]))
        assert time.monotonic() - started < 10, text[:20]


@pytest.mark.parametrize(
    "payload",
    [
        '{"name":"read_file","arguments":' + '{"a":' * 40 + '"x"' + ',"a":1}' * 40 + "}",
        '{"name":"edit_file","arguments":' + '{"a":' * 40 + '"x"' + ',"a":1}' * 40 + "}",
        '{"name":"edit_file","extra":' + '{"a":' * 40 + '"x"' + ',"a":1}' * 40 + "}",
        '{"name":"apply_patch","arguments":' + '{"a":' * 40 + '"x"' + ',"a":1}' * 40 + "}",
    ],
)
def test_duplicate_key_dag_in_tool_call_fails_closed_fast(payload: str) -> None:
    started = time.monotonic()
    found = m._decoded(dict(messages=[dict(role="assistant", content=payload)]))
    elapsed = time.monotonic() - started
    assert not found.complete
    assert elapsed < 1.0, elapsed


def test_shallow_duplicate_key_tool_calls_still_digest_normally() -> None:
    read_call = '{"name":"read_file","arguments":{"a":"x","a":1}}'
    edit_call = '{"name":"edit_file","arguments":{"a":"x","a":1}}'
    read_found = m._decoded(dict(messages=[dict(role="assistant", content=read_call)]))
    edit_found = m._decoded(dict(messages=[dict(role="assistant", content=edit_call)]))
    expected_arg: object = [{"a": 1}, {"a": "x"}, ["x", 1]]
    empty: d.Row = {}
    assert read_found.complete
    assert {frozenset({m._digest(("read_file", expected_arg, empty))})} <= read_found.chats
    assert edit_found.complete
    assert {frozenset({m._digest(("edit_file", expected_arg, empty))})} <= edit_found.chats
    assert m._digest(["edit_file", expected_arg, empty]) in edit_found.edits


@pytest.mark.parametrize("tool_name", ["read_file", "edit_file"])
def test_match_files_rejects_duplicate_key_dag_row_with_decode_limit(
    tmp_path: Path, tool_name: str
) -> None:
    payload = f'{{"name":"{tool_name}","arguments":' + '{"a":' * 40 + '"x"' + ',"a":1}' * 40 + "}"
    _assert_decode_limit(tmp_path, payload)


def test_large_integer_dag_fails_closed(tmp_path: Path) -> None:
    leaf = "[" + ",".join(["9" * 999] * 1900) + "]"
    payload = '{"name":"read_file","arguments":' + '{"a":' * 11 + leaf + ',"a":1}' * 11 + "}"
    started = time.monotonic()
    found = m._decoded(dict(messages=[dict(role="assistant", content=payload)]))
    elapsed = time.monotonic() - started
    assert not found.complete
    assert elapsed < 0.1, elapsed
    _assert_decode_limit(tmp_path, payload)


def test_large_write_has_independent_digest_budget() -> None:
    arguments = dict(path="out.txt", content="x" * 1_000_000)
    payload = json.dumps(dict(name="write_file", arguments=arguments))
    found = m._decoded(dict(messages=[dict(role="assistant", content=payload)]))
    assert found.complete
    assert found.edits


def _assert_decode_limit(tmp_path: Path, payload: str) -> None:
    arms = pool(3, ("ledger",))
    hostile = arms["swarmlab_verified"][0]
    hostile["messages"][1]["content"] = payload
    source, events = write_source(tmp_path, arms)
    started = time.monotonic()
    report = m.match_files(source, events, tmp_path / "out", rows_per_family=2)
    elapsed = time.monotonic() - started
    assert elapsed < 1.0, elapsed
    assert report["rejected"]["swarmlab_verified"] == {"decode_limit": 1}
    assert report["arms"]["swarmlab_verified"]["rows"] == 2


def test_repeated_and_unusual_json_hides_nothing() -> None:
    quoted = json.dumps(DIFF)
    (expected,) = m._patches(DIFF)
    for text in (
        f'{{"x": {quoted}, "x": "other"}}',
        f'{{"x": "other", "x": {quoted}}}',
        f'{{"n": NaN, "big": 1e999, "x": {quoted}}}',
        f'{{"n": {"9" * 5000}, "x": {quoted}}}',
        f'broken {{"x": 1, }} then {{"x": {quoted}',
        json.dumps({DIFF: 1}),
        json.dumps(DIFF).replace("\\n", "\n"),
    ):
        found = m._decoded(dict(messages=[dict(role="assistant", content=text)]))
        assert found.complete and m._digest(expected) in found.edits, text


def test_edits_in_odd_places_are_read() -> None:
    """Each needs its own decoding step. No other step finds these."""
    multiline = dict(EDIT, new_text="return n\nreturn 1")
    edit, longer = json.dumps(EDIT), json.dumps(multiline)
    indented = "\n".join("  " + line for line in ["~~~diff", *DIFF.split("\n"), "~~~"])
    contents: list[tuple[object, d.Row | str]] = [
        (f'{{"x": {edit}, "x": 1}}', EDIT),
        (f'{{"x": 1, "x": {edit}}}', EDIT),
        (longer.replace("\\n", "\n"), multiline),
        ([{DIFF: 1}], DIFF),
        (indented, DIFF),
    ]
    for content, expected in contents:
        found = m._decoded(dict(messages=[dict(role="assistant", content=content)]))
        plain = json.dumps(expected) if isinstance(expected, dict) else expected
        wanted = m._decoded(dict(messages=[dict(role="assistant", content=plain)]))
        assert wanted.edits and wanted.edits <= found.edits, content


def test_split_strings_are_joined_in_the_order_the_output_has() -> None:
    """Rows are written with sorted keys, so selection has to see that order too."""
    arms, held_out, trained, _ = endpoints(False)
    for row in (trained, held_out):
        given = dict(b_body=DIFF[44:], a_headers=DIFF[:44])
        trajectory(row, dict(name="submit", arguments=given))
    everyone = [*(row for rows in arms.values() for row in rows), held_out]
    with pytest.raises(m.InfeasibleMatchError):
        m.match_arms(arms, [held_out], HARNESS, events_for_all([*everyone, *HARNESS]))


def carriers(name: str, call: d.Row) -> dict[str, d.Row]:
    """Every way an assistant message can hold one call besides ``tool_calls``."""
    action = json.dumps(dict(tool=call["name"], args=call["arguments"]))
    return {
        "legacy": dict(content=name, function_call=call),
        "part": dict(
            content=[
                dict(type="text", text=name),
                dict(type="tool_use", id=name, name=call["name"], input=call["arguments"]),
            ]
        ),
        "text": dict(content=f"I am {name}. {action}"),
        "fenced": dict(content=f"I am {name}, {{so}}.\n```json\n{action}\n```\nDone {{ok}}."),
        "item": dict(call, type="function_call"),
    }


@pytest.mark.parametrize("carrier", ["legacy", "part", "text", "fenced", "item"])
@pytest.mark.parametrize("between_arms", [False, True])
def test_edits_are_read_from_every_kind_of_call(carrier: str, between_arms: bool) -> None:
    arms, held_out, trained, _ = endpoints(False)
    other = arms["swarmlab_verified"][0] if between_arms else held_out
    call: d.Row = dict(name="edit_file", arguments=EDIT)
    trajectory(trained, call)
    trajectory(other, dict(name="bash", arguments=dict(cmd="pwd")))
    trusted = events_for_all([*(r for rows in arms.values() for r in rows), held_out, *HARNESS])
    m.match_arms(arms, [held_out], HARNESS, trusted)
    turn = carriers("other", call)[carrier]
    other["messages"].append(turn if carrier == "item" else dict(turn, role="model"))
    with pytest.raises(m.InfeasibleMatchError):
        m.match_arms(arms, [held_out], HARNESS, trusted)


@pytest.mark.parametrize("place", ["text", "reasoning", "patch_diff", "metadata", "legacy"])
@pytest.mark.parametrize("reverse", [False, True])
def test_a_patch_is_read_wherever_a_row_holds_it(place: str, reverse: bool) -> None:
    arms, held_out, copied, named = endpoints(reverse)
    trajectory(copied, dict(name="finish", arguments=dict(summary=DIFF)))
    bridge = make("bridge", "openfrontier")
    bridge.update(parent_attempt_id=named["attempt_id"], token_count=0)
    if place == "text":
        bridge["messages"][1]["content"] = f"The fix is\n\n{DIFF}\n- all tests pass"
    elif place == "reasoning":
        bridge["messages"][1]["reasoning_content"] = f"I would send\n{DIFF}"
    elif place == "legacy":
        call = dict(name="finish", arguments=json.dumps(dict(summary=f"Sent:\n{DIFF}")))
        bridge["messages"][1]["function_call"] = call
    elif place == "metadata":
        bridge["metadata"] = {"patch_diff": DIFF}
    else:
        bridge[place] = DIFF
    assert_firewalled(arms, [held_out], bridge, [], place)


def test_patches_in_prompts_and_tool_results_are_not_edits() -> None:
    """Every row of a task may be shown the same patch."""
    arms, held_out, *_ = endpoints(False)
    everyone = [*(row for rows in arms.values() for row in rows), held_out]
    for row in everyone:
        trajectory(row, dict(name="bash", arguments=dict(cmd=f"git show {row['attempt_id']}")))
        row["messages"][0]["content"] = f"{row['attempt_id']}: review\n{DIFF}"
        row["messages"][4]["content"] = DIFF
    report = m.match_arms(arms, [held_out], HARNESS, events_for_all([*everyone, *HARNESS])).report
    assert not any(report["firewall"].values()) and not any(report["shared_between_arms"].values())


def test_patch_reading_stops_where_the_patch_does() -> None:
    (alone,) = m._patches(DIFF)
    for text in (f"- a\n{DIFF}\n- b", f"{DIFF}+ c", DIFF.replace("\n", " \r\n"), f"@@ x\n{DIFF}"):
        assert m._patches(text) == [alone], text
    assert m._patches(DIFF.replace("-1 +1", "-1,1 +1,1")) == [alone]
    assert m._patches(DIFF + "\\ No newline at end of file") == [alone]
    assert len(m._patches(DIFF * 2 + ENVELOPE + "\n" + DIFF)) == 4
    for text in ("--- a\n+++ b\n", "@@ -1 +1 @@\n-a\n+b", "*** Begin Patch\n*** Add File: a"):
        assert m._patches(text) == []
    started = time.monotonic()
    m._patches("*** Begin Patch\n--- a\n+++ b\n@@\n" * 50_000)
    assert time.monotonic() - started < 10


@pytest.mark.parametrize("shared", [False, True])
def test_a_patch_in_the_summary_of_bridge_output(tmp_path: Path, shared: bool) -> None:
    """``corpus_bridge`` keeps ``finish`` arguments. Each arm looks and edits differently."""
    from test_corpus_bridge_and_promotion import _episode, _make_trace_dict

    arms: Arms = {}
    for n, arm in enumerate(m.ARM_FILES):
        traces: list[d.Row] = []
        for i in range(3):
            value = i if shared else 10 * n + i
            diff = f"--- a/x.py\n+++ b/x.py\n@@ -1 +1 @@\n-x=1\n+x={value}\n"
            steps = _episode("ls")[:1]
            for name, args in (
                ("bash", dict(cmd=f"ls {arm}")),
                ("edit_file", dict(path="x.py", old_text="x=1"[n:], new_text=f"x={value}"[n:])),
                ("finish", dict(summary=diff)),
            ):
                action = dict(
                    content="",
                    reasoning_content=f"{arm} {i} {name}",
                    tool_calls=[dict(name=name, arguments=args)],
                )
                step = dict(source="trajectory", step_index=len(steps), tool="llm.turn")
                step["input_summary"] = "model=test finish_reason=tool_calls"
                steps.append(dict(step, output_summary=json.dumps(action)))
                step = dict(source="trajectory", step_index=len(steps), tool=name)
                step.update(input_summary=json.dumps(args), observation_complete=True)
                steps.append(dict(step, output_summary="ok"))
            meta: dict[str, object] = dict(
                security_acceptance=True,
                served_model="qwen",
                provider_model="qwen",
                rights_class="open_weight_oss",
            )
            traces.append(
                _make_trace_dict(
                    problem_id=f"{PACK}:ledger",
                    attempt_id=f"{arm}-{i}",
                    receipt_id=f"r-{arm}-{i}",
                    patch_diff=diff,
                    tool_trace=steps,
                    witness_meta=meta,
                )
            )
        path = tmp_path / f"{arm}.jsonl"
        path.write_text("".join(json.dumps(t) + "\n" for t in traces))
        build_corpus(path, tmp_path / arm)
        arms[arm] = d.read_rows(tmp_path / arm / "sft_train.jsonl")
        assert arms[arm]
        for row in arms[arm]:
            extra = make(row["metadata"]["attempt_id"], arm)
            extra["request_ids"] += [f"{extra['request_id']}-{k}" for k in (2, 3)]
            for key in ("messages", "attempt_id", "pack_id", "task_id", "problem_id"):
                del extra[key]
            row["metadata"].update(extra)
    flat = [row["metadata"] for rows in arms.values() for row in rows]
    trusted = events_for_all([*flat, *REPO, *HARNESS])
    size = min(map(len, arms.values()))
    if shared:
        with pytest.raises(m.InfeasibleMatchError) as error:
            m.match_arms(arms, REPO, HARNESS, trusted, rows_per_family=size)
        assert error.value.report["shared_between_arms"]["rows_tied_by_edits"] >= 2
    else:
        m.match_arms(arms, REPO, HARNESS, trusted, rows_per_family=size)


@pytest.mark.parametrize("by_edit", [False, True])
def test_rows_tied_by_edits_and_by_answers_are_counted_apart(by_edit: bool) -> None:
    """One setup write common to all rows, or one common answer, ties a whole pool."""
    arms = pool(2, ("ledger",))
    everyone = [row for rows in arms.values() for row in rows]
    for row in everyone:
        if by_edit:
            trajectory(
                row, dict(name="write_file", arguments=dict(path="t/__init__.py", content=""))
            )
        else:
            row["messages"][1]["content"] = "return x"
    with pytest.raises(m.InfeasibleMatchError, match="distinct answers or edits") as error:
        m.match_arms(arms, REPO, HARNESS, events_for_all([*everyone, *REPO, *HARNESS]))
    report = error.value.report
    assert report["shared_between_arms"] == {
        "rows_tied_by_answers": 0 if by_edit else 6,
        "rows_tied_by_edits": 6 if by_edit else 0,
        "answer_blocks": 0 if by_edit else 1,
        "edit_blocks": 1 if by_edit else 0,
    }
    (family,) = report["families"]
    assert family["rows_tied_by_edits"] == (6 if by_edit else 0)
    assert not any(map(len, report["rejected"].values()))


def test_a_rejected_row_links_a_solution_edit_between_arms() -> None:
    arms, *_ = endpoints(False)
    trajectory(arms["swarmlab_verified"][0], SAME_EDITS[0][0])
    child = make("child", "openfrontier")
    trajectory(child, SAME_EDITS[0][1])
    child.update(parent_attempt_id=arms["openfrontier"][0]["attempt_id"], token_count=0)
    trusted = events_for_all([*(r for rows in arms.values() for r in rows), *REPO, *HARNESS])
    m.match_arms(arms, REPO, HARNESS, trusted)
    arms["openfrontier"].append(child)
    with pytest.raises(m.InfeasibleMatchError, match="distinct answers"):
        m.match_arms(arms, REPO, HARNESS, trusted)


def test_shared_inspection_with_distinct_edits_builds() -> None:
    arms = pool(3)
    held_out = copy.deepcopy(REPO[0])
    everyone = [row for rows in arms.values() for row in rows]
    for row in (*everyone, held_out):
        name = row["attempt_id"]
        trajectory(row, dict(name="edit_file", arguments=dict(EDIT, new_text=name)))
        row["messages"][1]["tool_calls"][0]["function"]["arguments"] = dict(cmd="ls")
    trusted = events_for_all([*everyone, held_out, *HARNESS])
    report = m.match_arms(arms, [held_out], HARNESS, trusted, rows_per_family=2).report
    assert not any(report["firewall"].values())


@pytest.mark.parametrize("conflict", [dict(token_count=2), dict(messages="unreadable"), None])
def test_an_unmergeable_row_still_links_two_arms(conflict: d.Row | None) -> None:
    """The bridge is a child of the B row and holds the whole reply of the C row."""
    arms, *_ = endpoints(False)
    run(arms)
    bridge = make("bridge", "openfrontier")
    bridge.update(parent_attempt_id=arms["openfrontier"][0]["attempt_id"], token_count=0)
    bridge["messages"][1] = copy.deepcopy(arms["unverified_matched"][0]["messages"][1])
    bridge["metadata"] = conflict or {}
    arms["openfrontier"].append(bridge)
    with pytest.raises(m.InfeasibleMatchError, match="distinct answers") as error:
        run(arms)
    report = error.value.report
    assert not any(report["firewall"].values())
    expected = "malformed_row" if conflict else "invalid_token_count"
    assert report["rejected"]["openfrontier"] == {expected: 1}


def test_joining_many_rows_keeps_nothing_per_match() -> None:
    """Every pair of 24 calls is a chat of its own, and 1,500 rows hold all 24."""
    names = [str(n) for n in range(24)]
    rows: list[d.Row] = [{"messages": [call_turn(*names)]} for _ in range(1500)]
    rows += [{"messages": [call_turn(*pair)]} for pair in combinations(names, 2)]
    tracemalloc.start()
    try:
        assert len(set(m._firewall_groups(rows).full)) == 1
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    # One key per match would keep 414,000 tuples, more than 40 MB.
    assert peak < 25_000_000


@pytest.mark.parametrize("reverse", [False, True])
def test_text_that_spells_out_one_fields_calls_is_a_copy(reverse: bool) -> None:
    arms, held_out, copied, named = endpoints(reverse)
    copied["messages"][1]["content"] = '["tool_calls",[{"name":"foo"}]]'
    bridge = make("bridge", "openfrontier")
    bridge.update(parent_attempt_id=named["attempt_id"], token_count=0)
    bridge.update(messages=[call_turn("bar")], chosen=[call_turn("foo")])
    assert_firewalled(arms, [held_out], bridge, [], reverse)


def test_conflicting_fields_are_merged_in_every_way() -> None:
    row: d.Row = {key: [call_turn(f"top-{key}")] for key in CONVERSATIONS}
    row["metadata"] = {key: [call_turn(f"meta-{key}")] for key in CONVERSATIONS}
    seen = m._broad(row).sequences
    for choice in product(("top", "meta"), repeat=4):
        merged = [
            call_turn(f"{part}-{key}") for part, key in zip(choice, CONVERSATIONS, strict=True)
        ]
        assert m._speech({"messages": merged}).answers <= seen


def firewall_counts(rows: int, *, text: int = 0, calls: int = 0, edits: int = 0) -> dict[str, int]:
    """The report section when no row is reached by identifiers and all were eligible."""
    return {
        "linked_rows": rows,
        "linked_only_by_reply": rows,
        "linked_by_text": text,
        "linked_by_calls": calls,
        "linked_by_edits": edits,
        "eligible_rows_lost_to_replies": rows,
    }


def test_a_common_first_call_does_not_join_trajectories() -> None:
    """Rows share a call, but no row holds every call of another."""
    arms = pool(2, ("ledger",))
    held_out = copy.deepcopy(REPO[0])
    everyone = [row for rows in arms.values() for row in rows]
    for row in (*everyone, held_out):
        row["messages"].insert(1, call_turn("list", f"edit {row['attempt_id']}"))
        row["request_ids"].append(f"{row['request_id']}-2")
    trusted = events_for_all([*everyone, held_out, *HARNESS])
    report = m.match_arms(arms, [held_out], HARNESS, trusted).report
    assert not any(report["firewall"].values())
    # Once the shared call is all that the held-out row calls, nothing is left to tell apart.
    held_out["messages"][1] = call_turn("list")
    with pytest.raises(m.InfeasibleMatchError) as error:
        m.match_arms(arms, [held_out], HARNESS, trusted)
    assert error.value.report["firewall"] == firewall_counts(6, calls=6)


def test_call_comparison_is_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    arms = pool(2, ("ledger",))
    for rows in arms.values():
        for row in rows:
            row["messages"][1] = call_turn("list", row["attempt_id"])
            row["messages"][1]["reasoning_content"] = row["attempt_id"]
    run(arms)
    monkeypatch.setattr(m, "_MAX_CALL_CHECKS", 3)
    with pytest.raises(ValueError, match="too many rows share tool calls"):
        run(arms)


def test_comparison_cost_counts_every_intersection(monkeypatch: pytest.MonkeyPatch) -> None:
    """One row holds the rarest call, but its chat still needs three intersections."""
    rows: list[d.Row] = [{"messages": [call_turn("a", "b", "c", "d")]}]
    monkeypatch.setattr(m, "_MAX_CALL_CHECKS", 3)
    m._firewall_groups(rows)
    monkeypatch.setattr(m, "_MAX_CALL_CHECKS", 2)
    with pytest.raises(ValueError, match="too many rows share tool calls"):
        m._firewall_groups(rows)


def test_a_reply_shared_with_held_out_data_is_refused_and_counted() -> None:
    """The builder keeps separate generations apart. The firewall does not trust them."""
    arms = pool(3, ("ledger",))
    held_out = copy.deepcopy(REPO[0])
    held_out["messages"][1]["content"] = "Done."
    for row in arms["openfrontier"][:2]:
        row["messages"][1]["content"] = " done. "
    trusted = events_for(*arms.values(), [held_out], HARNESS)
    report = m.match_arms(arms, [held_out], HARNESS, trusted).report
    assert report["rejected"]["openfrontier"] == {"held_out_link": 2}
    assert report["firewall"] == firewall_counts(2, text=2)
    one = {arm: rows[:1] for arm, rows in arms.items()}
    with pytest.raises(ValueError, match="a reply with held-out data"):
        m.verify_match(one, [held_out], HARNESS, Fraction(1, 2))


def test_tool_only_answers_use_the_builder_fingerprint(tmp_path: Path) -> None:
    """A text answer that spells out a tool call is the same answer to the builder."""
    arms = pool(1, ("ledger",))
    for rows in arms.values():
        rows[0]["token_count"] = 100
    tool_only(arms["openfrontier"][0])
    source, events = write_source(tmp_path / "ok", arms)
    m.match_files(source, events, tmp_path / "ok/out", tolerance=Fraction(0))
    for name in m.HELD_OUT_FILES:
        (tmp_path / "ok/out" / name).write_bytes((source / name).read_bytes())
    d.build_ablation(tmp_path / "ok/out", events, tmp_path / "ok/built", "qwen")
    literal = '["tool_calls",[{"name":"foo"}]]'
    arms["unverified_matched"][0]["messages"][1]["content"] = literal
    source, events = write_source(tmp_path / "bad", arms)
    with pytest.raises(m.InfeasibleMatchError, match="distinct answers"):
        m.match_files(source, events, tmp_path / "bad/out", tolerance=Fraction(0))
    with pytest.raises(ValueError, match="overlapping arm content"):
        d.build_ablation(source, events, tmp_path / "bad/built", "qwen")


TURNS: list[d.Row] = [
    dict(content="One  Answer"),
    dict(content=[dict(type="text", text="one"), dict(type="text", text="ANSWER")]),
    dict(content="", tool_calls=[{"id": "1", "function": {"name": "foo", "arguments": {"a": 1}}}]),
    dict(content=None, tool_calls=[{"function": {"arguments": {"a": 1}, "name": "foo"}}]),
    dict(content="", tool_calls=[{"name": "foo"}, {"name": "[REDACTED]"}]),
    dict(content="", tool_calls=[{"name": "foo"}, {"name": " "}]),
    dict(content='["tool_calls",[{"name":"foo"}]]'),
    dict(content="text", tool_calls=[{"name": "foo"}]),
]


def test_answers_collide_exactly_when_the_builder_says_so() -> None:
    chats = [list(chat) for size in (1, 2) for chat in product(TURNS, repeat=size)]
    chats = [[dict(turn, role="assistant") for turn in chat] for chat in chats]
    mine = [m._speech({"messages": chat}).answers for chat in chats]
    theirs = [d._answers(chat) for chat in chats]
    for a, b in product(range(len(chats)), repeat=2):
        assert mine[a].isdisjoint(mine[b]) == theirs[a].isdisjoint(theirs[b]), (chats[a], chats[b])


@pytest.mark.parametrize("held_out_is_short", [False, True])
@pytest.mark.parametrize(
    ("pack", "blocked"),
    [("oss-ticket-pack-v1", True), ("oss-ticket-pack-v2", True), ("other-pack-v1", False)],
)
def test_family_aliases_meet_at_the_firewall(
    held_out_is_short: bool, pack: str, blocked: bool
) -> None:
    long_name = f"{pack}:window"
    held_out = copy.deepcopy(REPO[0])
    if held_out_is_short:
        held_out["problem_family"] = "window"
    arms = pool(1, ("ledger",))
    for rows in arms.values():
        rows[0].update(pack_id=pack, problem_id=f"{pack}:ledger")
        rows[0]["problem_family"] = long_name if held_out_is_short else "window"
    trusted = events_for(*arms.values(), [held_out], HARNESS)
    if not blocked:
        m.match_arms(arms, [held_out], HARNESS, trusted)
        return
    with pytest.raises(m.InfeasibleMatchError) as error:
        m.match_arms(arms, [held_out], HARNESS, trusted)
    for found in error.value.report["rejected"].values():
        assert found == {"held_out_problem_family": 1}
    with pytest.raises(ValueError, match="scope with held-out data"):
        m.verify_match(arms, [held_out], HARNESS)


HELD_OUT_LABELS = ["held_out", "held-out", "held_out_repo", "Held Out Harness", "holdout", "test"]


@pytest.mark.parametrize("label", HELD_OUT_LABELS)
@pytest.mark.parametrize("in_metadata", [False, True])
def test_a_held_out_label_blocks_the_row_and_its_task(label: str, in_metadata: bool) -> None:
    mark: d.Row = {"metadata": {"split": label}} if in_metadata else {"split": label}
    arms = pool(2)
    arms["openfrontier"][0].update(mark, harness_id="h")
    with pytest.raises(m.InfeasibleMatchError, match=f"{PACK}:ledger$") as error:
        run(arms)
    rejected = error.value.report["rejected"]
    assert rejected["openfrontier"]["held_out_marker"] == 1
    assert sum(rejected["swarmlab_verified"].values()) == 2
    assert selected(run(arms, drop_families=True).report) == {f"{PACK}:rolling": 2}
    # Only the task is shared here, and the marked row is malformed as well.
    arms = pool(1, ("ledger",))
    other = make("marked", "openfrontier")
    other.update(harness_id="h", repo_id="r", problem_family="f", token_count=0, **mark)
    arms["openfrontier"].append(other)
    with pytest.raises(m.InfeasibleMatchError) as error:
        run(arms)
    rejected = error.value.report["rejected"]
    assert rejected["swarmlab_verified"] == {"marked_held_out_problem_id": 1}
    # The same task name in another pack stays usable.
    other.update(pack_id="kernel-v1", problem_id="kernel-v1:ledger")
    assert run(arms).report["rejected"]["swarmlab_verified"] == {}


@pytest.mark.parametrize(
    ("label", "key", "blocked"),
    [
        ("held_out", "harness_id", False),
        ("held_out", "repo_id", False),
        ("held_out_repo", "harness_id", False),
        ("held_out_repo", "repo_id", True),
        ("held_out_harness", "harness_id", True),
        ("held_out_harness", "repo_id", False),
    ],
)
def test_a_label_holds_out_the_scope_it_names(label: str, key: str, blocked: bool) -> None:
    arms = pool(1, ("ledger",))
    marked = make("marked", "openfrontier", "elsewhere")
    marked.update(harness_id="h", split=label)
    marked[key] = arms["openfrontier"][0][key]
    arms["openfrontier"].append(marked)
    if not blocked:
        run(arms)
        return
    with pytest.raises(m.InfeasibleMatchError) as error:
        run(arms)
    assert error.value.report["rejected"]["swarmlab_verified"] == {f"marked_held_out_{key}": 1}


@pytest.mark.parametrize("mark", [dict(never_train=True), dict(split="val")])
def test_generic_marks_block_linked_rows_but_not_the_task(mark: d.Row) -> None:
    arms = pool(2, ("ledger",))
    marked = dict(make("marked", "openfrontier"), **mark)
    arms["openfrontier"].append(marked)
    assert run(arms).report["arms"]["openfrontier"]["rows"] == 2
    marked["parent_attempt_id"] = arms["openfrontier"][0]["attempt_id"]
    report = run(arms).report
    assert report["rejected"]["openfrontier"]["held_out_link"] == 1
    assert report["arms"]["openfrontier"]["rows"] == 1


def test_training_split_labels_are_accepted() -> None:
    arms = pool(1)
    arms["openfrontier"][0]["split"] = " Train"
    arms["openfrontier"][1]["metadata"] = {"split": "train"}
    arms["swarmlab_verified"][0]["split"] = None
    assert run(arms).report["arms"]["openfrontier"]["rows"] == 2


def test_a_family_lost_to_an_unknown_split_label_is_named() -> None:
    arms = pool(1)
    for rows in arms.values():
        rows[1]["split"] = "trian"
    with pytest.raises(m.InfeasibleMatchError, match=f"{PACK}:rolling$"):
        run(arms)


@pytest.mark.parametrize("label", ["val", " Validation "])
def test_a_validation_only_family_does_not_block_the_pool(label: str) -> None:
    arms = pool(1, ("ledger",))
    extra = make("extra", "openfrontier", "separate")
    extra["split"] = label
    arms["openfrontier"].append(extra)
    report = run(arms).report
    assert report["rejected"]["openfrontier"] == {"validation_split": 1}
    assert selected(report) == {f"{PACK}:ledger": 1} and short(report) == []
    extra["parent_attempt_id"] = arms["openfrontier"][0]["attempt_id"]
    with pytest.raises(m.InfeasibleMatchError):
        run(arms)
    del extra["parent_attempt_id"]
    for unknown in ("vall", "sft_train"):
        extra["split"] = unknown
        with pytest.raises(m.InfeasibleMatchError, match=f"{PACK}:separate$"):
            run(arms)


def test_ancestor_lists_and_split_keys_link_attempts() -> None:
    for change in (dict(lineage_attempt_ids=["x", "window"]), dict(split_key="window")):
        arms = pool(1, ("ledger",))
        arms["openfrontier"][0].update(change)
        with pytest.raises(m.InfeasibleMatchError) as error:
            run(arms)
        assert error.value.report["rejected"]["openfrontier"] == {"held_out_link": 1}


def test_only_the_first_row_of_a_group_is_offered() -> None:
    """Documented limit: a better length later in the group is not tried."""
    arms = pool(1, ("ledger",))
    for rows in arms.values():
        rows[0]["token_count"] = 100
    twins = [make(f"twin{i}", "openfrontier", tokens=12) for i in range(50)]
    first = arms["openfrontier"][0]
    twin = next(row for row in twins if m._digest(row) < m._digest(first))
    twin["root_attempt_id"] = first["attempt_id"]
    twin["note"] = next(i for i in range(1000) if m._digest({**twin, "note": i}) < m._digest(first))
    arms["openfrontier"].append(twin)
    with pytest.raises(m.InfeasibleMatchError, match="local_optimum"):
        run(arms)


@pytest.mark.parametrize(
    "key",
    [
        "attempt_id",
        "root_attempt_id",
        "parent_attempt_id",
        "episode_id",
        "record_id",
        "receipt_id",
        "split_key",
    ],
)
def test_each_identifier_links_rows(key: str) -> None:
    arms = pool(1, ("ledger",))
    arms["openfrontier"][0][key] = "shared"
    run(arms)
    arms["swarmlab_verified"][0][key] = " SHARED"
    with pytest.raises(m.InfeasibleMatchError, match="too few independent rows"):
        run(arms)
    with pytest.raises(ValueError, match="share an identifier"):
        m.verify_match(arms, REPO, HARNESS)


@pytest.mark.parametrize("secret", FAKE_KEYS)
@pytest.mark.parametrize("place", ["problem_family", "pack_id", "metadata", "served_model"])
def test_credentials_in_rejected_rows_never_reach_the_output(
    tmp_path: Path, secret: str, place: str
) -> None:
    arms = pool(2)
    bad = make("bad", "openfrontier", "extra")
    if place == "metadata":
        bad["metadata"] = {"problem_family": secret}
    else:
        bad[place] = secret
    arms["openfrontier"].append(bad)
    source, events = write_source(tmp_path, arms)
    failed = cli(source, "--events", events, "--out", tmp_path / "no")
    assert failed.returncode == 3, failed.stderr
    report = json.loads(failed.stderr)
    assert sum(report["rejected"]["openfrontier"].values()) == 1
    out = tmp_path / "out"
    done = cli(source, "--events", events, "--out", out, "--drop-families")
    assert done.returncode == 0, done.stderr
    written = b"".join(snapshot(out).values()).decode()
    for text in (failed.stderr, failed.stdout, done.stderr, done.stdout, written):
        assert secret.casefold() not in text.casefold()
    if place in ("problem_family", "metadata"):
        assert "[REDACTED]" in short(report) and "[REDACTED]" in failed.stderr


def test_report_guard_refuses_a_credential() -> None:
    with pytest.raises(ValueError, match="credential detected") as error:
        m._checked({"nested": [{FAKE_KEYS[0]: 1}]})
    assert FAKE_KEYS[0] not in str(error.value)


def test_family_named_like_a_credential_field_is_reported() -> None:
    assert selected(run(pool(1, ("token-bucket",))).report) == {f"{PACK}:token-bucket": 1}


def test_family_spelled_two_ways_is_refused(tmp_path: Path) -> None:
    arms = pool(2)
    for row in arms["openfrontier"][:2]:
        row["problem_family"] = "ledger"
    with pytest.raises(m.InfeasibleMatchError, match="spelled in several ways") as error:
        run(arms)
    found = {"family": f"{PACK}:ledger", "reason": "inconsistent_names"}
    assert error.value.report["infeasible_families"] == [found]
    assert selected(run(arms, drop_families=True).report) == {f"{PACK}:rolling": 2}
    with pytest.raises(ValueError, match="spelled differently"):
        m.verify_match(arms, REPO, HARNESS)
    # The short name is fine when every arm uses it, and the builder agrees.
    arms = pool(1, ("ledger",))
    for rows in arms.values():
        rows[0].update(problem_family="Ledger ", token_count=100)
    source, events = write_source(tmp_path, arms)
    m.match_files(source, events, tmp_path / "out")
    for name in m.HELD_OUT_FILES:
        (tmp_path / "out" / name).write_bytes((source / name).read_bytes())
    d.build_ablation(tmp_path / "out", events, tmp_path / "built", "qwen")


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (dict(provider_model_verified=False), "rights_amber"),
        (dict(served_model="claude"), "rights_red"),
        (dict(request_id=None, request_ids=None), "missing_request_id"),
        (dict(attempt_id="other"), "not_attested"),
        (dict(episode_id=None), "not_attested"),
        (dict(problem_id=None, task_id=None), "missing_problem_id"),
        (dict(harness_id=None), "missing_harness_id"),
        (dict(messages=[{"role": "assistant", "content": ""}]), "invalid_messages"),
        (dict(note=FAKE_KEYS[0]), "sensitive_text"),
    ],
)
@pytest.mark.parametrize("which", [0, 1])
def test_held_out_rows_must_satisfy_the_builder(
    tmp_path: Path, change: d.Row, reason: str, which: int
) -> None:
    sets = [REPO, HARNESS]
    sets[which] = [{**sets[which][0], **change}]
    arms = pool(1, ("ledger",))
    for rows in arms.values():
        rows[0]["token_count"] = 100
    trusted = events_for(*arms.values(), REPO, HARNESS)
    with pytest.raises(ValueError, match=f"{m.HELD_OUT_FILES[which]} row 1: {reason}"):
        m.match_arms(arms, sets[0], sets[1], trusted)
    source, events = write_source(tmp_path, arms)
    (source / m.HELD_OUT_FILES[which]).write_text(json.dumps(sets[which][0]) + "\n")
    with pytest.raises(ValueError):
        d.build_ablation(source, events, tmp_path / "built", "qwen")


def test_unverified_and_verified_arms_need_one_teacher() -> None:
    def teach(rows: list[d.Row], model: str) -> None:
        for row in rows:
            row.update(served_model=model, provider_model=model)

    arms = pool(2)
    teach(arms["openfrontier"], "deepseek-v3")
    report = run(arms).report
    assert report["arms"]["openfrontier"]["teachers"] == {"deepseek-v3": 4}
    assert report["arms"]["unverified_matched"]["teachers"] == {"qwen": 4}
    teach(arms["unverified_matched"], "deepseek-v3")
    with pytest.raises(m.InfeasibleMatchError, match="split both files by served_model"):
        run(arms)
    with pytest.raises(ValueError, match="different teachers"):
        m.verify_match(arms, REPO, HARNESS)
    mixed = pool(2)
    teach(mixed["swarmlab_verified"][:1], "deepseek-v3")
    with pytest.raises(m.InfeasibleMatchError, match=r"mix teachers \(deepseek-v3, qwen\)"):
        run(mixed)


def test_unverified_rows_labelled_verified_are_counted() -> None:
    arms = pool(3)
    arms["unverified_matched"][0]["witness_verified"] = True
    report = run(arms).report
    assert report["rejected"]["unverified_matched"] == {"unverified_row_labelled_verified": 1}
    assert report["unverified_arm"]["rejected_as_verified"] == 1
    assert "biased towards failures" in report["unverified_arm"]["note"]


def test_group_across_families_is_rejected() -> None:
    arms = pool(3)
    arms["openfrontier"][0]["root_attempt_id"] = "both"
    arms["swarmlab_verified"][-1]["root_attempt_id"] = "both"
    report = run(arms).report
    assert report["rejected"]["openfrontier"] == {"group_spans_families": 1}
    assert report["rejected"]["swarmlab_verified"] == {"group_spans_families": 1}


@pytest.mark.parametrize("arm", ["openfrontier", "unverified_matched"])
@pytest.mark.parametrize("kind", ["same", "no_reasoning", "extra_turn"])
def test_copies_are_used_once(arm: str, kind: str) -> None:
    arms = {a: rows[:1] for a, rows in pool(1, ("ledger",)).items()}
    source = arms["swarmlab_verified"][0]["messages"][1]
    turn = {**source, "content": f" {source['content'].upper()}\n"}
    if kind == "no_reasoning":
        del turn["reasoning_content"]
    copied = make("copy", arm)
    copied["messages"] = [turn]
    if kind == "extra_turn":
        copied["messages"].append(dict(role="assistant", content="ok", reasoning_content="r"))
        copied["request_ids"].append("swr-second")
    arms[arm] = [copied]
    trusted = events_for(*arms.values(), REPO, HARNESS)
    trusted.append({**trusted[0], **events_for([copied])[0], "request_id": "swr-second"})
    with pytest.raises(
        m.InfeasibleMatchError, match=f"distinct answers or edits in: {PACK}:ledger"
    ):
        m.match_arms(arms, REPO, HARNESS, trusted)
    with pytest.raises(ValueError, match="overlapping arm content"):
        d._check_arm_overlap(arms)


def test_one_answer_never_reaches_two_arms_even_with_separate_reasoning() -> None:
    arms = pool(1, ("ledger",))
    for rows in arms.values():
        rows[0]["messages"][1]["content"] = "the one obvious fix"
    d._check_arm_overlap(arms)  # The builder accepts these. The matcher is stricter.
    with pytest.raises(
        m.InfeasibleMatchError, match=f"distinct answers or edits in: {PACK}:ledger"
    ):
        run(arms)
    with pytest.raises(ValueError, match="share an answer"):
        m.verify_match(arms, REPO, HARNESS)


def test_an_arm_may_repeat_an_answer_with_new_reasoning() -> None:
    """Three distinct answers can fill three arms, and two cannot."""
    arms = pool(4, ("ledger",))
    for arm, rows in arms.items():
        for row in rows:
            row["messages"][1]["content"] = f"fix for {arm}"
    result = run(arms, rows_per_family=4)
    assert [result.report["arms"][arm]["distinct_answers"] for arm in arms] == [1, 1, 1]
    for row in arms["openfrontier"]:
        row["messages"][1]["content"] = "FIX for  swarmlab_verified"
    with pytest.raises(m.InfeasibleMatchError) as error:
        run(arms)
    (found,) = error.value.report["families"]
    assert (found["capacity"], found["answer_groups"]) == (0, 2)


def test_answer_shared_by_two_families_and_arms_is_rejected() -> None:
    arms = pool(3)
    left, right = arms["openfrontier"][0], arms["swarmlab_verified"][-1]
    for row in (left, right):
        row["messages"][1]["content"] = "return x"
    result = run(arms)
    for arm in ("openfrontier", "swarmlab_verified"):
        assert result.report["rejected"][arm] == {"answer_spans_families": 1}
    assert names(result).isdisjoint({left["attempt_id"], right["attempt_id"]})
    # One arm may use an answer in both families.
    arms = pool(1)
    for row in arms["openfrontier"]:
        row["messages"][1]["content"] = "return x"
    assert run(arms).report["arms"]["openfrontier"]["rows"] == 2


def test_unverified_arm_is_not_filtered_by_result() -> None:
    plain, labelled = pool(4), pool(4)
    outcomes: list[d.Row] = [dict(witness_passed=True), dict(witness_passed=False, verdict="fail")]
    for i, row in enumerate(labelled["unverified_matched"]):
        row.update(outcomes[i % 2])
    expected, result = run(plain).report, run(labelled).report
    assert result["rejected"]["unverified_matched"] == {}
    assert result["eligible_rows"] == expected["eligible_rows"]
    assert result["arms"]["unverified_matched"]["rows"] == 8


ROW_CHANGES: dict[str, list[object]] = {
    "problem_family": ["window", " Window", "p-v1:window", "p-v2:window", "q:window"],
    "repo_id": ["o/r", "https://github.com/O/r.git", "git@github.com:o/r", "o/x"],
    "harness_id": ["h", "H "],
    "problem_id": ["t", "p-v1:t", "p-v2:t", "q:t"],
    "pack_id": ["p-v1", "p-v2", "q"],
    "root_attempt_id": ["a", " A"],
    "split_key": ["a", "b"],
    "record_id": ["a", "b"],
    "request_ids": [["a"], ["a", "b"]],
    "messages": [make("same", "openfrontier")["messages"]],
}


@settings(max_examples=400, deadline=None)
@given(data=st.data())
def test_every_leak_the_builder_sees_is_seen_here(data: st.DataObject) -> None:
    rows: list[d.Row] = []
    for name in ("one", "two"):
        row = make(name, "openfrontier", name)
        row.update(harness_id=name, pack_id=None, task_id=None, problem_id=name, request_id=None)
        for key in data.draw(st.sets(st.sampled_from(sorted(ROW_CHANGES)), max_size=3)):
            row[key] = data.draw(st.sampled_from(ROW_CHANGES[key]))
        rows.append(row)
    try:
        d.validate_splits(rows[:1], rows[1:], [])
    except ValueError as exc:
        if "leakage" in str(exc):
            linked = len(set(m._firewall_groups(rows).full)) == 1
            assert linked or m._external(rows[1:]).overlap(rows[0]), (str(exc), rows)


def test_same_task_name_in_another_pack_is_another_task() -> None:
    held_out = dict(held("ledger"), harness_id="window")
    trusted = events_for(*pool(2).values(), [held_out], HARNESS)
    assert m.match_arms(pool(2), [held_out], HARNESS, trusted).report["rejected"] == {
        arm: {} for arm in m.ARM_FILES
    }
    bare = pool(2)
    for row in bare["openfrontier"][:2]:
        row.update(pack_id=None, problem_id="ledger")
    with pytest.raises(m.InfeasibleMatchError) as error:
        m.match_arms(bare, [held_out], HARNESS, trusted)
    assert error.value.report["rejected"]["openfrontier"] == {"held_out_problem_id": 2}
    # Inside training, one short family name in two packs is two families.
    arms = pool(2, ("ledger",))
    for arm, rows in arms.items():
        for row in rows:
            row["problem_family"] = "ledger"
            if arm == "openfrontier":
                row.update(pack_id="kernel-v1", problem_id="kernel-v1:ledger")
    with pytest.raises(m.InfeasibleMatchError) as error:
        run(arms)
    assert short(error.value.report) == [f"{PACK}:ledger", "kernel-v1:ledger"]


def test_many_families_match_exactly_and_quickly(tmp_path: Path) -> None:
    """Skewed token counts still reach equal totals that ``build_ablation`` accepts."""
    rng = random.Random(11)
    arms = pool(30, tuple(f"family{i}" for i in range(16)))
    for rows in arms.values():
        for row in rows:
            row["token_count"] = int(rng.lognormvariate(6, 1.2)) + 50
    source, events = write_source(tmp_path, arms)
    started = time.monotonic()
    report = m.match_files(
        source, events, tmp_path / "out", tolerance=Fraction(0), rows_per_family=20
    )
    assert time.monotonic() - started < 60
    assert selected(report) == {f"{PACK}:family{i}": 20 for i in range(16)}
    assert {(a["rows"], a["tokens"]) for a in report["arms"].values()} == {
        (320, report["arms"]["openfrontier"]["tokens"])
    }
    for name in m.HELD_OUT_FILES:
        (tmp_path / "out" / name).write_bytes((source / name).read_bytes())
    d.build_ablation(tmp_path / "out", events, tmp_path / "built", "qwen")


def test_infeasible_reports_what_was_achieved() -> None:
    arms = pool(2, ("ledger",))
    for row in arms["swarmlab_verified"]:
        row["token_count"] = 1000
    with pytest.raises(m.InfeasibleMatchError, match="spread above tolerance") as error:
        run(arms)
    report = error.value.report
    totals = [report["arms"][arm]["tokens"] for arm in m.ARM_FILES]
    assert totals == [207, 209, 2000]
    assert report["spread"] == 1793
    assert report["tolerance_achieved"] == 1793 / 2000
    with pytest.raises(m.InfeasibleMatchError, match="too few independent rows") as error:
        run(pool(2), rows_per_family=3)
    found = error.value.report["families"]
    assert [family["capacity"] for family in found] == [2, 2]


def test_tolerance_boundary_is_exact() -> None:
    arms = pool(1, ("ledger",))
    for arm, tokens in zip(arms, (98, 99, 100), strict=True):
        arms[arm][0]["token_count"] = tokens
    assert run(arms).report["tolerance_achieved"] == 0.02
    with pytest.raises(m.InfeasibleMatchError):
        run(arms, tolerance=Fraction(1, 51))


def test_unservable_family_is_dropped_or_refused() -> None:
    arms = pool(3)
    arms["openfrontier"] = arms["openfrontier"][:3]
    for options in ({}, dict(rows_per_family=1)):
        with pytest.raises(m.InfeasibleMatchError, match=f"{PACK}:rolling$"):
            run(arms, **options)
        report = run(arms, drop_families=True, **options).report
        assert short(report) == [f"{PACK}:rolling"]
        assert selected(report) == {f"{PACK}:ledger": 3 if not options else 1}


def test_fully_rejected_family_is_still_named() -> None:
    arms = pool(2)
    for rows in arms.values():
        for row in rows[2:]:
            row["served_model"] = "claude"
    with pytest.raises(m.InfeasibleMatchError, match=f"{PACK}:rolling$"):
        run(arms)


def test_verify_match_catches_tampering() -> None:
    arms = run(pool(4)).arms
    m.verify_match(arms, REPO, HARNESS)
    fewer = {**arms, "openfrontier": arms["openfrontier"][1:]}
    with pytest.raises(ValueError, match="family counts"):
        m.verify_match(fewer, REPO, HARNESS)
    heavy = copy.deepcopy(arms)
    heavy["openfrontier"][0]["token_count"] += 500
    with pytest.raises(ValueError, match="token totals"):
        m.verify_match(heavy, REPO, HARNESS)
    linked = copy.deepcopy(arms)
    linked["openfrontier"][0]["parent_attempt_id"] = linked["unverified_matched"][0]["attempt_id"]
    with pytest.raises(ValueError, match="share an identifier"):
        m.verify_match(linked, REPO, HARNESS)
    with pytest.raises(ValueError, match="leakage"):
        m.verify_match(arms, [dict(REPO[0], harness_id="sweep")], HARNESS)


@pytest.mark.parametrize(
    "options",
    [
        dict(tolerance=Fraction(1)),
        dict(rows_per_family=0),
        dict(rows_per_family=65),
        dict(max_steps=-1),
    ],
)
def test_bad_options_are_refused(options: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="must be"):
        run(pool(1), **options)


@settings(max_examples=60, deadline=None)
@given(seed=st.integers(0, 2**32), size=st.integers(1, 7))
def test_order_does_not_matter(seed: int, size: int) -> None:
    rng = random.Random(seed)
    arms = pool(size)
    everyone = [row for rows in arms.values() for row in rows]
    for row in everyone:
        row["token_count"] = rng.randint(50, 150)
        if rng.random() < 0.3:
            row["parent_attempt_id"] = rng.choice(everyone)["attempt_id"]
        if rng.random() < 0.3:
            row["messages"][1]["content"] = f"common {rng.randint(0, 5)}"
    shuffled = {arm: rng.sample(rows, len(rows)) for arm, rows in arms.items()}

    def outcome(given_arms: Arms) -> str:
        try:
            result = run(given_arms, drop_families=True)
        except m.InfeasibleMatchError as exc:
            return json.dumps(exc.report)
        return json.dumps([result.arms, result.report])

    assert outcome(arms) == outcome(shuffled)


# --- Brute force -----------------------------------------------------------------------

UNITS = st.lists(
    st.tuples(
        st.integers(0, 5),
        st.dictionaries(st.integers(0, 2), st.integers(1, 30), min_size=1),
    ),
    min_size=1,
    max_size=8,
)


def optimum(units: list[m._Unit], quotas: dict[str, int]) -> tuple[int, int] | None:
    """Return the best score over every assignment of units to arms."""
    best: tuple[int, int] | None = None
    for owners in product(*([None, *unit.picks] for unit in units)):
        used = [(u, a) for u, a in zip(units, owners, strict=True) if a is not None]
        counts = Counter((u.family, a) for u, a in used)
        if any(counts[f, a] != quotas.get(f, 0) for f in ("f", "g") for a in range(3)):
            continue
        if len({(u.block, a) for u, a in used}) != len({u.block for u, _ in used}):
            continue
        score = m._score([sum(u.picks[a][0] for u, a in used if a == arm) for arm in range(3)])
        best = score if best is None else min(best, score)
    return best


@settings(max_examples=200, deadline=None)
@given(drawn=UNITS)
def test_search_against_brute_force(
    drawn: list[tuple[int, dict[int, int]]],
) -> None:
    units = [
        m._Unit("fg"[block % 2], block, {a: (t, {}) for a, t in picks.items()})
        for block, picks in drawn
    ]
    quotas: dict[str, int] = {}
    for family in ("f", "g"):
        members = [u for u in units if u.family == family]
        capacity = m._share(members)[0]
        assert optimum(members, {family: capacity}) is not None
        assert optimum(members, {family: capacity + 1}) is None
        if capacity:
            quotas[family] = capacity
    if not quotas:
        return
    search = m._Search(units, quotas)
    start = m._score(search.totals)
    steps, stopped = search.run(1_000)
    assert steps < 1_000 and stopped in ("exact", "local_optimum")
    used = Counter((units[u].family, a) for u, a in search.owner.items())
    assert used == Counter({(f, a): q for f, q in quotas.items() for a in range(3)})
    held_by = {(units[u].block, a) for u, a in search.owner.items()}
    assert len(held_by) == len({block for block, _ in held_by})
    for arm in range(3):
        mine = [units[u].picks[arm][0] for u, a in search.owner.items() if a == arm]
        assert search.totals[arm] == sum(mine)
    best = optimum(units, quotas)
    assert best is not None and best <= m._score(search.totals) <= start


def singles(*choices: list[int]) -> list[m._Unit]:
    pairs = [(arm, tokens) for arm, found in enumerate(choices) for tokens in found]
    return [m._Unit("f", i, {arm: (tokens, {})}) for i, (arm, tokens) in enumerate(pairs)]


def test_common_total_is_found_when_every_arm_must_move() -> None:
    search = m._Search(singles([12, 100], [13, 100], [13, 100]), {"f": 1})
    assert search.totals == [12, 13, 13]
    search.run(100)
    assert search.totals == [100, 100, 100]


@settings(max_examples=200, deadline=None)
@given(
    choices=st.lists(st.lists(st.integers(1, 500), min_size=1, max_size=6), min_size=3, max_size=3),
    common=st.integers(1, 500),
    at=st.integers(0, 5),
)
def test_one_row_per_arm_always_reaches_a_common_total(
    choices: list[list[int]], common: int, at: int
) -> None:
    for tokens in choices:
        tokens.insert(at, common)
    search = m._Search(singles(*choices), {"f": 1})
    search.run(1_000)
    assert m._score(search.totals)[0] == 0


def test_pair_search_is_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    units = singles([19, 1, 8], [13, 12], [14, 10])
    search = m._Search(units, {"f": 1})
    assert search.run(100)[1] == "local_optimum" and search.totals == [8, 12, 10]
    monkeypatch.setattr(m, "_MAX_PAIR_ROUNDS", 0)
    search = m._Search(units, {"f": 1})
    assert search.run(100) == (0, "pair_limit") and search.totals == [19, 13, 14]
    arms = pool(2, ("ledger",))
    for row in arms["swarmlab_verified"]:
        row["token_count"] = 1000
    with pytest.raises(m.InfeasibleMatchError, match="work limit reached"):
        run(arms)


def test_steps_strictly_improve_and_obey_the_limit() -> None:
    rng = random.Random(3)
    units = [
        m._Unit("f", 3 * i + a, {a: (rng.randint(1, 10_000), {})})
        for a in range(3)
        for i in range(40)
    ]
    scores = [m._score(m._Search(units, {"f": 20}).totals)]
    search = m._Search(units, {"f": 20})
    while search.run(1)[0]:
        scores.append(m._score(search.totals))
        if scores[-1][0] == 0:
            break
    assert len(scores) > 2 and all(b < a for a, b in pairwise(scores))
    assert m._Search(units, {"f": 20}).run(0) == (0, "step_limit")


# --- Files and script ------------------------------------------------------------------


def snapshot(path: Path) -> dict[str, bytes]:
    return {str(p.relative_to(path)): p.read_bytes() for p in path.rglob("*") if p.is_file()}


def cli(*args: object, hash_seed: int = 0) -> subprocess.CompletedProcess[str]:
    command = [sys.executable, "-B", str(SCRIPT), *map(str, args)]
    env = {**os.environ, "PYTHONHASHSEED": str(hash_seed)}
    return subprocess.run(command, capture_output=True, text=True, env=env)


def test_empty_messages_with_chosen(tmp_path: Path) -> None:
    source, events = write_source(tmp_path, pool(3))
    arm = "swarmlab_verified"
    bad = make("bad", arm)
    bad.update(messages=[], chosen=[dict(role="assistant", content="other answer")])
    with (source / m.ARM_FILES[arm]).open("a") as stream:
        stream.write(json.dumps(bad) + "\n")
    report = m.match_files(source, events, tmp_path / "ok")
    assert report["rejected"][arm] == {"invalid_messages": 1}
    assert report["arms"][arm]["rows"] == 6

    held: d.Row = {**REPO[0], "messages": [], "chosen": bad["chosen"]}
    (source / m.HELD_OUT_FILES[0]).write_text(json.dumps(held) + "\n")
    with pytest.raises(ValueError, match=r"held_out_repo.jsonl row 1: invalid_messages"):
        m.match_files(source, events, tmp_path / "bad")


def test_parent_traversal_never_creates_directories(tmp_path: Path) -> None:
    source, events = write_source(tmp_path, pool(3))
    ghost = tmp_path / "ghost"
    with pytest.raises(ValueError, match="invalid output path"):
        m.match_files(source, events, ghost / "..")
    assert not ghost.exists()


def test_cli_zero_denominator(tmp_path: Path) -> None:
    done = cli(tmp_path, "--events", "events", "--out", tmp_path / "out", "--tolerance", "1/0")
    assert done.returncode == 2
    assert "invalid tolerance" in done.stderr and "Traceback" not in done.stderr


def test_cli(tmp_path: Path) -> None:
    source, events = write_source(tmp_path, pool(5))
    before = snapshot(source)
    out = tmp_path / "new/out"
    done = cli(source, "--events", events, "--out", out, "--rows-per-family", 3)
    assert done.returncode == 0, done.stderr
    report = json.loads(done.stdout)
    assert report == json.loads((out / m.REPORT_FILE).read_text())
    assert {p.name for p in out.iterdir()} == {*m.ARM_FILES.values(), m.REPORT_FILE}
    for arm, file in m.ARM_FILES.items():
        rows = d.read_rows(out / file)
        assert report["arms"][arm]["tokens"] == sum(r["token_count"] for r in rows)
        assert report["arms"][arm]["rows"] == len(rows) == 6
        assert report["arms"][arm]["unselected_rows"] == 10 - len(rows)
    again = cli(source, "--events", events, "--out", out)
    assert again.returncode == 2 and "already exists" in again.stderr
    refused = cli(source, "--events", events, "--out", tmp_path / "no", "--rows-per-family", 9)
    assert refused.returncode == 3
    assert json.loads(refused.stderr)["status"] == "infeasible"
    assert snapshot(source) == before
    assert {p.name for p in tmp_path.iterdir()} == {"in", "events.jsonl", "new"}
    assert [p.name for p in out.parent.iterdir()] == ["out"]


def test_output_bytes_do_not_depend_on_the_hash_seed(tmp_path: Path) -> None:
    """One row of a block is linked by an ID and by an answer, so unions can swap order."""
    arms = pool(1, ("ledger",))
    arms["openfrontier"] = [make(f"b{i}", "openfrontier") for i in range(4)]
    for i, content in enumerate(("other", "same", "another", "same")):
        arms["openfrontier"][i]["messages"][1]["content"] = content
    arms["openfrontier"][3]["root_attempt_id"] = "b0"
    for rows in arms.values():
        for row in rows:
            row.update(token_count=100, n=11)
    source, events = write_source(tmp_path, arms)
    found: list[dict[str, bytes]] = []
    for seed in range(1, 7):
        out = tmp_path / f"out{seed}"
        done = cli(source, "--events", events, "--out", out, hash_seed=seed)
        assert done.returncode == 0, done.stderr
        found.append(snapshot(out))
    assert all(files == found[0] for files in found)


@pytest.mark.parametrize(
    "text", ['{"a": NaN}', '{"a": 1e999}', '{"a": 1, "a": 2}', "[]", "", "{", '"\\ud800"']
)
def test_bad_lines_refuse_the_file(tmp_path: Path, text: str) -> None:
    source, events = write_source(tmp_path, pool(1))
    (source / "unverified.jsonl").write_text(text + "\n")
    with pytest.raises(ValueError, match=r"unverified\.jsonl:1"):
        m.match_files(source, events, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_limits_and_symlinks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source, events = write_source(tmp_path, pool(2))
    link = tmp_path / "link"
    link.symlink_to(source)
    for bad_source, bad_out in ((link, tmp_path / "out"), (source, link / "out")):
        with pytest.raises(ValueError, match="symlink"):
            m.match_files(bad_source, events, bad_out)
    monkeypatch.setattr(m, "MAX_ROWS", 3)
    with pytest.raises(ValueError, match="or 3 rows"):
        m.match_files(source, events, tmp_path / "out")
    monkeypatch.setattr(m, "MAX_LINE_BYTES", 50)
    with pytest.raises(ValueError, match="over 50 bytes"):
        m.match_files(source, events, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_errors_do_not_repeat_the_callers_paths(tmp_path: Path) -> None:
    source, events = write_source(tmp_path, pool(1))
    secret = FAKE_KEYS[0]
    broken = tmp_path / f"{secret}.jsonl"
    broken.write_text("not json")
    link = tmp_path / f"{secret}-link"
    link.symlink_to(source)
    blocked = tmp_path / f"{secret}-file"
    blocked.write_text("")
    calls = [
        (source, broken, tmp_path / "out"),
        (source, tmp_path / secret, tmp_path / "out"),
        (link, events, tmp_path / "out"),
        (tmp_path / secret, events, tmp_path / "out"),
        (source, events, link / "out"),
        (source, events, blocked / "out"),
        (source, events, blocked),
    ]
    for given_source, given_events, out in calls:
        done = cli(given_source, "--events", given_events, "--out", out)
        assert done.returncode == 2 and "error: " in done.stderr
        assert secret not in done.stderr + done.stdout


def test_failed_publish_leaves_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source, events = write_source(tmp_path, pool(2))
    before = {p.name for p in tmp_path.iterdir()}

    def fail(staging: Path, out: Path) -> None:
        raise OSError("rename failed")

    monkeypatch.setattr(m, "atomic_place_new", fail)
    with pytest.raises(OSError, match="rename failed"):
        m.match_files(source, events, tmp_path / "out")
    assert {p.name for p in tmp_path.iterdir()} == before


def one_answer(size: int = 6) -> Arms:
    arms = pool(size, ("ledger",))
    for rows in arms.values():
        for row in rows:
            row["messages"][1]["content"] = "return x"
    return arms


def test_convergent_answers_match_only_on_request_and_then_build(tmp_path: Path) -> None:
    arms = one_answer()
    with pytest.raises(m.InfeasibleMatchError, match="distinct answers"):
        run(arms)
    for i, row in enumerate(row for rows in arms.values() for row in rows):
        row["token_count"] = 100 + i % 3
    source, events = write_source(tmp_path, arms)
    out = tmp_path / "out"
    report = m.match_files(
        source, events, out, tolerance=Fraction(0), rows_per_family=3, allow_convergent=True
    )
    assert report["allow_convergent"] and report["exact_match"]
    for name in m.HELD_OUT_FILES:
        (out / name).write_bytes((source / name).read_bytes())
    manifest = d.build_ablation(out, events, tmp_path / "built", "qwen")
    assert manifest["convergent_answer_rows"] == 6


@pytest.mark.parametrize("reasoning", ["the same thought", None])
def test_convergent_rows_still_need_separate_reasoning(reasoning: str | None) -> None:
    arms = one_answer()
    for rows in arms.values():
        for row in rows:
            row["messages"][1]["reasoning_content"] = reasoning
    with pytest.raises(m.InfeasibleMatchError):
        run(arms, allow_convergent=True)


WRAPPED = ("```diff\n{}```", "{}", "Here is the fix:\n```diff\n{}```")
ONE_EDIT = "--- a/x.py\n+++ b/x.py\n@@ -1 +1 @@\n-x=1\n+x=2\n"


def one_edit() -> Arms:
    """The same patch in every row, in different prose per arm, so no two answers are equal."""
    arms = pool(2, ("ledger",))
    for wrapping, rows in zip(WRAPPED, arms.values(), strict=True):
        for row in rows:
            row["token_count"] = 100
            row["messages"][1]["content"] = wrapping.format(ONE_EDIT)
    return arms


def test_convergent_edits_need_separate_reasoning_too() -> None:
    arms = one_edit()
    with pytest.raises(m.InfeasibleMatchError):
        run(arms)
    result = run(arms, allow_convergent=True)
    assert all(len(rows) == 2 for rows in result.arms.values())
    m.verify_match(result.arms, REPO, HARNESS, allow_convergent=True)
    with pytest.raises(ValueError, match="share an answer or a solution edit"):
        m.verify_match(result.arms, REPO, HARNESS)


@pytest.mark.parametrize("reasoning", ["the same thought", None])
def test_rewrapped_copy_is_refused_with_convergent_answers(reasoning: str | None) -> None:
    arms = one_edit()
    for arm, rows in arms.items():
        del rows[1:]
        if reasoning or arm != "swarmlab_verified":
            rows[0]["messages"][1]["reasoning_content"] = reasoning
    with pytest.raises(m.InfeasibleMatchError):
        run(arms, allow_convergent=True)
    with pytest.raises(ValueError, match="share an answer or a solution edit"):
        m.verify_match(arms, REPO, HARNESS, allow_convergent=True)


@pytest.mark.parametrize("wrapping", WRAPPED)
def test_convergent_answers_do_not_relax_the_firewall(wrapping: str) -> None:
    arms, reply = one_edit(), copy.deepcopy(REPO[0])
    reply["messages"][1]["content"] = wrapping.format(ONE_EDIT)
    trusted = events_for(*arms.values(), [reply], HARNESS)
    with pytest.raises(m.InfeasibleMatchError) as error:
        m.match_arms(arms, [reply], HARNESS, trusted, allow_convergent=True)
    assert all(found == {"held_out_link": 2} for found in error.value.report["rejected"].values())
    with pytest.raises(ValueError, match="held-out data"):
        m.verify_match(arms, [reply], HARNESS, allow_convergent=True)


@pytest.mark.parametrize("allow_convergent", [False, True])
@pytest.mark.parametrize("harness", [False, True])
def test_verify_match_refuses_a_held_out_row_it_cannot_read(
    allow_convergent: bool, harness: bool
) -> None:
    arms = run(pool(1)).arms
    m.verify_match(arms, REPO, HARNESS, allow_convergent=allow_convergent)
    repo, chunks = copy.deepcopy((REPO, HARNESS))
    (chunks if harness else repo)[0]["messages"][1]["reasoning_content"] = "[" * 200_000
    with pytest.raises(ValueError, match="unusable held-out rows: decode_limit"):
        m.verify_match(arms, repo, chunks, allow_convergent=allow_convergent)


@pytest.mark.parametrize("by_edit", [False, True])
@pytest.mark.parametrize(
    ("thoughts", "separate"),
    [
        (["read the loop", "cache the sum"], True),
        # Equality is exact after folding, so one changed word makes a turn separate.
        (["scan the input twice", "drop the outer copy"], True),
        (["scan the input", "cache the sum"], False),
        (["read the loop", "  DROP the\nouter  loop "], False),
        # A common turn counts wherever it stands.
        (["drop the outer loop", "cache the sum"], False),
        (["read the loop", None], False),
        ([None, "cache the sum"], False),
        (["cache the sum"], False),
        (["read the loop", "cache the sum", "check it"], False),
    ],
)
def test_convergent_reasoning_is_compared_on_every_turn(
    thoughts: list[str | None], separate: bool, by_edit: bool
) -> None:
    arms = one_edit() if by_edit else one_answer(1)
    told: dict[str, list[str | None]] = {
        "openfrontier": ["scan the input", "drop the outer loop"],
        "unverified_matched": thoughts,
        "swarmlab_verified": ["profile it", "hoist the constant"],
    }
    for arm, rows in arms.items():
        del rows[1:]
        user, last = rows[0]["messages"]
        *early, final = told[arm]
        # Only the final answer is common. The earlier ones differ, so they tie nothing.
        turns = [
            {"role": "assistant", "content": f"{arm} step {i}", "reasoning_content": thought}
            for i, thought in enumerate(early)
        ]
        rows[0]["messages"] = [user, *turns, {**last, "reasoning_content": final}]
        # The router must attest one request per turn.
        rows[0]["request_ids"] += [f"{rows[0]['request_id']}-{i}" for i in range(len(early))]
        rows[0]["token_count"] = 100
    events = events_for_all([*chain(*arms.values()), *REPO, *HARNESS])
    if separate:
        result = m.match_arms(arms, REPO, HARNESS, events, allow_convergent=True)
        assert all(len(rows) == 1 for rows in result.arms.values())
        m.verify_match(result.arms, REPO, HARNESS, allow_convergent=True)
        return
    with pytest.raises(m.InfeasibleMatchError) as error:
        m.match_arms(arms, REPO, HARNESS, events, allow_convergent=True)
    # Every row is usable by itself. Only the reasoning ties two arms together.
    assert not any(error.value.report["rejected"].values())
    refusal = "share an answer or a solution edit" if by_edit else "share an identifier or content"
    with pytest.raises(ValueError, match=refusal):
        m.verify_match(arms, REPO, HARNESS, allow_convergent=True)


def test_convergent_answers_flag_reaches_the_matcher(tmp_path: Path) -> None:
    arms = one_answer()
    for row in (row for rows in arms.values() for row in rows):
        row["token_count"] = 100
    source, events = write_source(tmp_path, arms)
    command = [sys.executable, "-B", str(SCRIPT), str(source), "--events", str(events), "--out"]
    refused = subprocess.run([*command, str(tmp_path / "no")], capture_output=True, text=True)
    assert refused.returncode != 0 and not (tmp_path / "no").exists()
    command += [str(tmp_path / "yes"), "--allow-convergent-answers"]
    subprocess.run(command, capture_output=True, text=True, check=True)
    assert json.loads((tmp_path / "yes" / m.REPORT_FILE).read_text())["allow_convergent"] is True
