"""RSI promotion ledger: chain, promotion rules, durable append and the offline verifier."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import subprocess
import sys
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from runpy import run_path
from typing import cast

import pytest

from swarmlab.contracts.hashing import canonical_sha256
from swarmlab.rsi import promotion_ledger as pl
from swarmlab.rsi.promotion_gate import PromotionPolicy, evaluate_promotion
from swarmlab.rsi.promotion_ledger import (
    EntryDraft,
    EntryKind,
    EntryRefused,
    LedgerDamaged,
    LedgerHead,
    LedgerUnreadable,
    Loop,
    Reason,
    append_entry,
    verify_ledger,
)

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "verify_rsi_promotion_ledger.py"
ID = "policy-main"
NOW = datetime(2026, 12, 24, 21, 0, tzinfo=UTC)

type Json = dict[str, object]


def h(label: str) -> str:
    return hashlib.sha256(label.encode()).hexdigest()


def promotion(new: str, old: str | None, **changes: object) -> EntryDraft:
    draft = EntryDraft(
        kind=EntryKind.PROMOTION,
        artifact_sha256=h(new),
        previous_artifact_sha256=None if old is None else h(old),
        holdout_receipt_sha256=h(f"receipt-{new}"),
        decision_sha256=h(f"decision-{new}"),
        rights_lane="green",
        recorded_at=NOW,
    )
    return replace(draft, **changes)


def rollback(to: str, old: str, returns_to: str | None) -> EntryDraft:
    return promotion(
        to, old, kind=EntryKind.ROLLBACK, returns_to=returns_to, decision_sha256=h(f"back-{to}")
    )


def add(
    path: Path,
    draft: EntryDraft,
    head: LedgerHead | None,
    ledger_id: str = ID,
    loop: Loop = Loop.POLICY,
) -> LedgerHead:
    return append_entry(path, draft, ledger_id=ledger_id, loop=loop, trusted_head=head)


def check(path: Path, head: LedgerHead | None = None) -> pl.LedgerReport:
    return verify_ledger(path, ledger_id=ID, loop=Loop.POLICY, trusted_head=head)


def build(
    path: Path, names: str = "abcd", ledger_id: str = ID, loop: Loop = Loop.POLICY
) -> list[LedgerHead]:
    """Promote ``names`` in order and return the head after each append."""
    heads: list[LedgerHead] = []
    old: str | None = None
    for name in names:
        heads.append(add(path, promotion(name, old), heads[-1] if heads else None, ledger_id, loop))
        old = name
    return heads


def load(path: Path) -> list[Json]:
    return [cast(Json, json.loads(line)) for line in path.read_bytes().splitlines()]


def dump(record: Json) -> bytes:
    text = json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return text.encode() + b"\n"


def seal(record: Json) -> Json:
    """Recompute an entry digest without calling the module under test."""
    body = {key: value for key, value in record.items() if key != "entry_digest"}
    digest = hashlib.sha256(b"swarmlab:rsi-promotion-entry:v1\0" + dump(body)[:-1]).hexdigest()
    return {**body, "entry_digest": digest}


def save(path: Path, records: list[Json]) -> None:
    path.write_bytes(b"".join(dump(record) for record in records))


def forge(path: Path, records: list[Json], start: int = 0) -> None:
    """Write ``records`` with every link and digest from ``start`` on recomputed."""
    out = records[:start]
    for record in records[start:]:
        parent = out[-1]["entry_digest"] if out else record["parent_digest"]
        out.append(seal({**record, "sequence": len(out) + 1, "parent_digest": parent}))
    save(path, out)


def damage(path: Path, head: LedgerHead | None = None) -> tuple[Reason, int | None]:
    with pytest.raises(LedgerDamaged) as caught:
        check(path, head)
    return caught.value.reason, caught.value.entry


def refusal(path: Path, draft: EntryDraft, head: LedgerHead | None) -> Reason:
    before = path.read_bytes()
    with pytest.raises(EntryRefused) as caught:
        add(path, draft, head)
    assert path.read_bytes() == before
    return caught.value.reason


# Format


def test_entry_format_and_digest_are_pinned(tmp_path: Path) -> None:
    path = tmp_path / "ledger.jsonl"
    head = add(path, promotion("a", "seed"), None)
    genesis = hashlib.sha256(
        b"swarmlab:rsi-promotion-genesis:v1\0"
        b'{"ledger_id":"policy-main","loop":"loop1_policy","schema_version":1}'
    ).hexdigest()
    expected = seal(
        {
            "schema_version": 1,
            "ledger_id": ID,
            "loop": "loop1_policy",
            "sequence": 1,
            "parent_digest": genesis,
            "kind": "promotion",
            "artifact_kind": "policy",
            "artifact_sha256": h("a"),
            "previous_artifact_sha256": h("seed"),
            "holdout_receipt_sha256": h("receipt-a"),
            "decision_sha256": h("decision-a"),
            "rights_lane": "green",
            "recorded_at": "2026-12-24T21:00:00.000000+00:00",
            "returns_to": None,
        }
    )
    assert path.read_bytes() == dump(expected)
    assert head == LedgerHead(1, cast(str, expected["entry_digest"]))
    assert LedgerHead.parse(str(head)) == head
    assert path.stat().st_mode & 0o777 == 0o600


def test_same_inputs_give_same_bytes_in_any_timezone(tmp_path: Path) -> None:
    build(tmp_path / "one")
    build(tmp_path / "two")
    assert (tmp_path / "one").read_bytes() == (tmp_path / "two").read_bytes()
    local = NOW.astimezone(timezone(timedelta(hours=5)))
    add(tmp_path / "three", promotion("a", None, recorded_at=local), None)
    assert (tmp_path / "one").read_bytes().startswith((tmp_path / "three").read_bytes())


def bakeoff_report(pack: str, base: float, cand: float) -> Json:
    """The parts of a ``swarmlab.rsi.bakeoff`` report that the promotion gate reads."""
    scores = {"base": base, "cand": cand}
    return {
        "policies": [{"name": pack}],
        "arms": {arm: {"failed_pools": 0} for arm in scores},
        "pools": [
            {
                "arm": arm,
                "pack": pack,
                "seed": seed,
                "valid": True,
                "relative_improvement": score,
            }
            for arm, score in scores.items()
            for seed in range(8)
        ],
        "comparisons": {},
    }


def test_real_promotion_decision_can_be_recorded(tmp_path: Path) -> None:
    """Bind the output of the existing decision writer, not only invented hashes."""
    decision = evaluate_promotion(
        bakeoff_report("p", 0.10, 0.25),
        policy=PromotionPolicy(baseline_arm="base", candidate_arm="cand", require_holdout=True),
        holdout_reports=(bakeoff_report("q", 0.10, 0.12),),
    )
    assert decision.verdict == "PROMOTE"
    (receipt,) = decision.holdout_report_sha256s
    digest = canonical_sha256(decision.to_dict())
    path = tmp_path / "ledger"
    head = add(
        path, promotion("a", None, holdout_receipt_sha256=receipt, decision_sha256=digest), None
    )
    (entry,) = check(path, head).entries
    assert (entry.holdout_receipt_sha256, entry.decision_sha256) == (receipt, digest)


# Chain tampering

FIELD_CHANGES: dict[str, tuple[object, Reason, Reason | None]] = {
    # field: (new value for entry 2, reason with no recomputing, reason with all recomputed)
    "schema_version": (2, Reason.SCHEMA, Reason.SCHEMA),
    "ledger_id": ("other", Reason.ENTRY_DIGEST, Reason.WRONG_LEDGER),
    "loop": ("loop2_checkpoint", Reason.INVALID_FIELD, Reason.INVALID_FIELD),
    "sequence": (3, Reason.ENTRY_DIGEST, Reason.SEQUENCE),
    "parent_digest": (h("x"), Reason.ENTRY_DIGEST, Reason.PARENT),
    "kind": ("rollback", Reason.ENTRY_DIGEST, Reason.ROLLBACK_TARGET),
    "artifact_kind": ("student_checkpoint", Reason.INVALID_FIELD, Reason.INVALID_FIELD),
    "artifact_sha256": (h("x"), Reason.ENTRY_DIGEST, Reason.PREVIOUS_ARTIFACT),
    "previous_artifact_sha256": (h("x"), Reason.ENTRY_DIGEST, Reason.PREVIOUS_ARTIFACT),
    # Nothing in the file contradicts these, so only a trusted head can catch them.
    "holdout_receipt_sha256": (h("x"), Reason.ENTRY_DIGEST, None),
    "decision_sha256": (h("x"), Reason.ENTRY_DIGEST, None),
    "rights_lane": ("amber", Reason.RIGHTS, Reason.RIGHTS),
    "recorded_at": ("2026-12-24T22:00:00.000000+00:00", Reason.ENTRY_DIGEST, None),
    "returns_to": (h("x"), Reason.ENTRY_DIGEST, Reason.ROLLBACK_TARGET),
    "entry_digest": (h("x"), Reason.ENTRY_DIGEST, None),
}


def test_field_changes_cover_every_field(tmp_path: Path) -> None:
    build(tmp_path / "ledger", "a")
    assert load(tmp_path / "ledger")[0].keys() == FIELD_CHANGES.keys()


@pytest.mark.parametrize("field", FIELD_CHANGES)
def test_changed_field(tmp_path: Path, field: str) -> None:
    path = tmp_path / "ledger"
    head = build(path)[-1]
    original = load(path)
    value, unsealed, recomputed = FIELD_CHANGES[field]
    changed = {**original[1], field: value}

    # Nothing recomputed.
    save(path, [original[0], changed, *original[2:]])
    assert damage(path) == (unsealed, 2)

    if field == "entry_digest":
        return
    # Only the changed entry's own digest recomputed: it, or the next link, breaks.
    save(path, [original[0], seal(changed), *original[2:]])
    reason, entry = damage(path)
    assert entry in {2, 3}
    assert reason is (recomputed if entry == 2 else Reason.PARENT)

    # Every later digest recomputed. sequence and parent_digest are left as changed.
    tail = [seal(changed)]
    for record in original[2:]:
        tail.append(seal({**record, "parent_digest": tail[-1]["entry_digest"]}))
    save(path, [original[0], *tail])
    if recomputed is None:
        assert len(check(path).entries) == 4
        assert damage(path, head) == (Reason.DIVERGES, 4)
    else:
        assert damage(path)[0] is recomputed


@pytest.mark.parametrize(
    ("order", "entry"),
    [
        ([0, 2, 1, 3], 2),
        ([0, 1, 1, 2, 3], 3),
        ([0, 1, 3], 3),
        ([1, 2, 3], 1),
        ([0, 1, 2, 3, 0], 5),
        ([0, 1, 2, 3, 3], 5),
    ],
    ids=["swap", "duplicate", "gap", "first-deleted", "replay-first", "replay-last"],
)
def test_reordering_replay_and_deletion(tmp_path: Path, order: list[int], entry: int) -> None:
    path = tmp_path / "ledger"
    build(path)
    records = load(path)
    save(path, [records[i] for i in order])
    assert damage(path) == (Reason.SEQUENCE, entry)
    # Renumbering without relinking moves the break to the parent digest.
    save(path, [seal({**records[i], "sequence": n}) for n, i in enumerate(order, 1)])
    reason, at = damage(path)
    assert reason is Reason.PARENT and at is not None and at <= entry


def test_deletion_with_full_recompute_needs_the_replaced_artifact_edited_too(
    tmp_path: Path,
) -> None:
    path = tmp_path / "ledger"
    head = build(path)[-1]
    records = load(path)
    kept = [records[0], records[2], records[3]]
    forge(path, kept, 1)
    assert damage(path) == (Reason.PREVIOUS_ARTIFACT, 2)
    kept[1] = {**kept[1], "previous_artifact_sha256": h("a")}
    forge(path, kept, 1)
    assert len(check(path).entries) == 3
    assert damage(path, head) == (Reason.SHORTER, 4)


def test_tail_cut_older_copy_and_rewrite_need_a_trusted_head(tmp_path: Path) -> None:
    path = tmp_path / "ledger"
    heads = build(path, "abc")
    older = path.read_bytes()
    heads.append(add(path, promotion("d", "c"), heads[-1]))
    records = load(path)

    save(path, records[:2])
    assert check(path).trusted_head is None
    assert damage(path, heads[-1]) == (Reason.SHORTER, 3)

    path.write_bytes(older)
    assert check(path).head == heads[2]
    assert damage(path, heads[-1]) == (Reason.SHORTER, 4)

    path.unlink()
    build(path, "wxyz")
    assert len(check(path).entries) == 4
    assert damage(path, heads[-1]) == (Reason.DIVERGES, 4)

    # A longer forgery diverges at the head even though its count is higher.
    path.unlink()
    build(path, "abcxyz")
    assert damage(path, heads[-1]) == (Reason.DIVERGES, 4)


def test_ledger_may_extend_the_trusted_head_but_the_extension_is_not_anchored(
    tmp_path: Path,
) -> None:
    path = tmp_path / "ledger"
    heads = build(path)
    for head in heads:
        report = check(path, head)
        assert (report.trusted_head, report.head) == (head, heads[-1])
    records = load(path)
    forge(path, [*records[:3], {**records[3], "decision_sha256": h("x")}], 3)
    check(path, heads[2])
    assert damage(path, heads[3]) == (Reason.DIVERGES, 4)


def test_entries_cannot_move_between_loops_or_ledgers(tmp_path: Path) -> None:
    path = tmp_path / "ledger"
    records: list[list[Json]] = []
    for ledger_id, loop in ((ID, Loop.POLICY), ("other", Loop.POLICY), (ID, Loop.CHECKPOINT)):
        path.unlink(missing_ok=True)
        build(path, "ab", ledger_id, loop)
        records.append(load(path))
    mine, other_ledger, other_loop = records
    assert len({cast(str, r[0]["entry_digest"]) for r in records}) == 3
    assert other_loop[0]["artifact_kind"] == "student_checkpoint"

    for foreign, reason in ((other_ledger, Reason.WRONG_LEDGER), (other_loop, Reason.WRONG_LOOP)):
        save(path, foreign)
        assert damage(path) == (reason, 1)
        save(path, [mine[0], foreign[1]])
        assert damage(path) == (reason, 2)
    # Relabelled and resealed, the first entry still hangs off the other ledger's genesis.
    save(path, [seal({**other_ledger[0], "ledger_id": ID})])
    assert damage(path) == (Reason.PARENT, 1)
    relabelled = {**other_loop[0], "loop": "loop1_policy", "artifact_kind": "policy"}
    save(path, [seal(relabelled)])
    assert damage(path) == (Reason.PARENT, 1)


# Promotion rules, on append and against a writer that ignores them


def both(tmp_path: Path, draft: EntryDraft, changes: Json) -> Reason:
    """The reason append refuses ``draft``, checked to match verify on the same forgery."""
    path = tmp_path / "ledger"
    head = build(path)[-1]
    reason = refusal(path, draft, head)
    records = load(path)
    template: Json = {
        **records[-1],
        "artifact_sha256": h("e"),
        "previous_artifact_sha256": h("d"),
        "holdout_receipt_sha256": h("receipt-e"),
        "decision_sha256": h("decision-e"),
    }
    forge(path, [*records, {**template, **changes}], 4)
    assert damage(path, head) == (reason, 5)
    return reason


@pytest.mark.parametrize(
    "lane", ["amber", "red", "unknown", "", "GREEN", " green", None, True, 1, ["green"], {}]
)
def test_only_the_green_lane_is_accepted(tmp_path: Path, lane: object) -> None:
    draft = promotion("e", "d", rights_lane=lane)
    assert both(tmp_path, draft, {"rights_lane": lane}) is Reason.RIGHTS


@pytest.mark.parametrize("receipt", [None, "", "0" * 64, h("")])
def test_missing_holdout_receipt_is_refused(tmp_path: Path, receipt: object) -> None:
    draft = promotion("e", "d", holdout_receipt_sha256=receipt)
    assert both(tmp_path, draft, {"holdout_receipt_sha256": receipt}) is Reason.RECEIPT_MISSING


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"holdout_receipt_sha256": h("receipt-b")}, Reason.RECEIPT_REPLAYED),
        ({"decision_sha256": h("decision-b")}, Reason.DECISION_REPLAYED),
        ({"previous_artifact_sha256": h("c")}, Reason.PREVIOUS_ARTIFACT),
        ({"previous_artifact_sha256": None}, Reason.PREVIOUS_ARTIFACT),
        ({"artifact_sha256": h("b")}, Reason.ARTIFACT_REUSED),
        ({"artifact_sha256": h("d")}, Reason.ARTIFACT_REUSED),
        ({"returns_to": h("x")}, Reason.ROLLBACK_TARGET),
        ({"kind": "rollback"}, Reason.ROLLBACK_TARGET),
        ({"kind": "rollback", "returns_to": h("x")}, Reason.ROLLBACK_TARGET),
        ({"kind": "deleted"}, Reason.INVALID_FIELD),
        ({"artifact_sha256": h("e").upper()}, Reason.INVALID_FIELD),
        ({"artifact_sha256": None}, Reason.INVALID_FIELD),
        ({"decision_sha256": "0" * 64}, Reason.INVALID_FIELD),
        ({"holdout_receipt_sha256": []}, Reason.INVALID_FIELD),
        ({"holdout_receipt_sha256": "0.93"}, Reason.INVALID_FIELD),
    ],
)
def test_rule_breaks(tmp_path: Path, changes: Json, reason: Reason) -> None:
    assert both(tmp_path, promotion("e", "d", **changes), changes) is reason


def test_rollback_names_the_entry_it_returns_to(tmp_path: Path) -> None:
    path = tmp_path / "ledger"
    heads = build(path)
    # The right entry for the wrong artifact, and the current artifact, are both refused.
    assert refusal(path, rollback("b", "d", heads[0].digest), heads[-1]) is Reason.ROLLBACK_TARGET
    assert refusal(path, rollback("d", "d", heads[3].digest), heads[-1]) is Reason.ROLLBACK_TARGET
    head = add(path, rollback("b", "d", heads[1].digest), heads[-1])
    # Going forward again to a known artifact is also a rollback, never a promotion.
    assert refusal(path, promotion("c", "b"), head) is Reason.ARTIFACT_REUSED
    head = add(path, promotion("e", "b"), head)
    entries = check(path, head).entries
    assert [e.kind.value for e in entries[-2:]] == ["rollback", "promotion"]
    assert entries[4].returns_to == entries[1].entry_digest


def test_starting_artifact_from_outside_the_ledger(tmp_path: Path) -> None:
    path = tmp_path / "ledger"
    head = add(path, promotion("a", "seed"), None)
    assert refusal(path, promotion("seed", "a"), head) is Reason.ARTIFACT_REUSED
    for draft, reason in (
        (promotion("a", "a"), Reason.ARTIFACT_REUSED),
        (rollback("a", "seed", h("x")), Reason.ROLLBACK_TARGET),
    ):
        with pytest.raises(EntryRefused) as caught:
            add(tmp_path / "new", draft, None)
        assert (caught.value.reason, caught.value.entry) == (reason, 1)
        assert not (tmp_path / "new").exists()


def test_time_is_recorded_but_not_ordered(tmp_path: Path) -> None:
    path = tmp_path / "ledger"
    head = build(path)[-1]
    naive = promotion("e", "d", recorded_at=NOW.replace(tzinfo=None))
    assert refusal(path, naive, head) is Reason.INVALID_FIELD
    head = add(path, promotion("e", "d", recorded_at=NOW - timedelta(days=9)), head)
    assert check(path, head).entries[-1].recorded_at == "2026-12-15T21:00:00.000000+00:00"


# Parsing


def _first(data: bytes) -> bytes:
    return data[: data.index(b"\n")]


MALFORMED: list[tuple[Callable[[bytes], bytes], Reason, int | None]] = [
    (lambda d: b"", Reason.EMPTY, None),
    (lambda d: d[:-1], Reason.TORN, 4),
    (lambda d: d[:-40], Reason.TORN, 4),
    (lambda d: d + b"{", Reason.TORN, 5),
    (lambda d: d + b"\n", Reason.BLANK_LINE, 5),
    (lambda d: b"\n" + d, Reason.BLANK_LINE, 1),
    (lambda d: d + b" \n", Reason.INVALID_JSON, 5),
    (lambda d: d + b"[]\n", Reason.INVALID_JSON, 5),
    (lambda d: d + b"\xff\n", Reason.INVALID_JSON, 5),
    (lambda d: d + b"[" * 2000 + b"\n", Reason.INVALID_JSON, 5),
    (lambda d: d + b"x" * 2049 + b"\n", Reason.LINE_TOO_LONG, 5),
    (lambda d: _first(d) + b"{}\n", Reason.INVALID_JSON, 1),
    (lambda d: b"\xef\xbb\xbf" + d, Reason.INVALID_JSON, 1),
    (lambda d: d.replace(b"\n", b"\r\n"), Reason.NON_CANONICAL, 1),
    (lambda d: d.replace(b":", b": ", 1), Reason.NON_CANONICAL, 1),
    (lambda d: d.replace(b"policy", b"\\u0070olicy", 1), Reason.NON_CANONICAL, 1),
    (lambda d: d.replace(b'"sequence":1', b'"sequence":NaN'), Reason.INVALID_JSON, 1),
    (lambda d: d.replace(b'"sequence":1', b'"sequence":1.0'), Reason.INVALID_FIELD, 1),
    (lambda d: d.replace(b'"sequence":1', b'"sequence":true'), Reason.INVALID_FIELD, 1),
    (lambda d: d.replace(b"{", b'{"kind":"promotion",', 1), Reason.DUPLICATE_KEY, 1),
    (lambda d: d.replace(b"{", b'{"score":0.9,', 1), Reason.WRONG_FIELDS, 1),
    (lambda d: d.replace(b'"returns_to":null,', b"", 1), Reason.WRONG_FIELDS, 1),
    (lambda d: d.replace(b'"schema_version":1', b'"schema_version":true'), Reason.SCHEMA, 1),
    (lambda d: d.replace(b"+00:00", b"Z", 1), Reason.INVALID_FIELD, 1),
    (lambda d: d.replace(b"2026-12-24T21", b"2026-13-24T21", 1), Reason.INVALID_FIELD, 1),
]


@pytest.mark.parametrize(("mutate", "reason", "entry"), MALFORMED)
def test_malformed_bytes(
    tmp_path: Path, mutate: Callable[[bytes], bytes], reason: Reason, entry: int | None
) -> None:
    path = tmp_path / "ledger"
    head = build(path)[-1]
    damaged = mutate(path.read_bytes())
    path.write_bytes(damaged)
    assert damage(path) == (reason, entry)
    # Append reports the same damage and repairs nothing.
    with pytest.raises(LedgerDamaged) as caught:
        add(path, promotion("e", "d"), head)
    assert (caught.value.reason, caught.value.entry) == (reason, entry)
    assert path.read_bytes() == damaged


def test_size_and_entry_limits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "ledger"
    head = build(path)[-1]
    size = path.stat().st_size
    monkeypatch.setattr(pl, "MAX_ENTRIES", 4)
    check(path, head)
    assert refusal(path, promotion("e", "d"), head) is Reason.TOO_MANY_ENTRIES
    monkeypatch.setattr(pl, "MAX_ENTRIES", 3)
    assert damage(path) == (Reason.TOO_MANY_ENTRIES, None)
    monkeypatch.setattr(pl, "MAX_ENTRIES", 4)
    monkeypatch.setattr(pl, "MAX_LEDGER_BYTES", size)
    check(path, head)
    monkeypatch.setattr(pl, "MAX_LEDGER_BYTES", size - 1)
    assert damage(path) == (Reason.FILE_TOO_LARGE, None)


@pytest.mark.parametrize(
    "text", ["", "1", "0:" + "a" * 64, "01:" + "a" * 64, "1:" + "A" * 64, "1:" + "a" * 64 + "\n"]
)
def test_malformed_trusted_head_is_rejected(text: str) -> None:
    with pytest.raises(ValueError, match="COUNT:DIGEST"):
        LedgerHead.parse(text)


# Files and appends


def test_links_and_special_files_are_refused(tmp_path: Path) -> None:
    real = tmp_path / "real"
    real.mkdir()
    head = build(real / "ledger")[-1]
    before = (real / "ledger").read_bytes()
    (tmp_path / "link").symlink_to(real / "ledger")
    (tmp_path / "linkdir").symlink_to(real)
    os.mkfifo(tmp_path / "fifo")
    for path, reason in (
        (tmp_path / "link", Reason.SYMLINK),
        (tmp_path / "linkdir" / "ledger", Reason.PARENT_NOT_DIRECTORY),
        (tmp_path / "fifo", Reason.NOT_REGULAR),
        (real, Reason.NOT_REGULAR),
        (tmp_path / "absent", Reason.MISSING),
        (tmp_path / "absent" / "ledger", Reason.MISSING),
    ):
        with pytest.raises(LedgerUnreadable) as verified:
            check(path, head)
        with pytest.raises(LedgerUnreadable) as appended:
            add(path, promotion("e", "d"), head)
        assert verified.value.reason is appended.value.reason is reason
    assert (real / "ledger").read_bytes() == before


def test_append_needs_the_head_unless_the_ledger_is_new(tmp_path: Path) -> None:
    path = tmp_path / "ledger"
    heads = build(path)
    assert refusal(path, promotion("e", "d"), None) is Reason.EXISTS
    save(path, load(path)[:2])
    with pytest.raises(LedgerDamaged) as caught:
        add(path, promotion("c", "b"), heads[-1])
    assert caught.value.reason is Reason.SHORTER
    path.unlink()
    with pytest.raises(LedgerUnreadable) as gone:
        add(path, promotion("a", None), heads[-1])
    assert gone.value.reason is Reason.MISSING
    assert not path.exists()


@pytest.mark.parametrize("step", ["fsync", "replace"])
def test_interrupted_append_leaves_the_old_ledger(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, step: str
) -> None:
    path = tmp_path / "ledger"
    head = build(path)[-1]
    before = path.read_bytes()

    def fail(*_args: object, **_kwargs: object) -> None:
        raise OSError("disk")

    with monkeypatch.context() as patch:
        patch.setattr(pl.os, step, fail)
        with pytest.raises(OSError, match="disk"):
            add(path, promotion("e", "d"), head)
    assert path.read_bytes() == before
    assert os.listdir(tmp_path) == ["ledger"]
    assert add(path, promotion("e", "d"), head).count == 5


def test_append_syncs_file_then_renames_then_syncs_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "ledger"
    head = build(path)[-1]
    path.chmod(0o640)
    steps: list[str] = []
    real_fsync, real_replace, real_fchmod = os.fsync, os.replace, os.fchmod

    def fchmod(fd: int, mode: int) -> None:
        # Private until the content is written, whatever the ledger's own mode is.
        assert os.fstat(fd).st_mode & 0o777 == 0o600
        steps.append("mode")
        real_fchmod(fd, mode)

    def fsync(fd: int) -> None:
        steps.append("dir" if os.path.isdir(f"/proc/self/fd/{fd}") else "file")
        real_fsync(fd)

    def rename(src: str, dst: str, *, src_dir_fd: int, dst_dir_fd: int) -> None:
        steps.append("rename")
        real_replace(src, dst, src_dir_fd=src_dir_fd, dst_dir_fd=dst_dir_fd)

    monkeypatch.setattr(pl.os, "fchmod", fchmod)
    monkeypatch.setattr(pl.os, "fsync", fsync)
    monkeypatch.setattr(pl.os, "replace", rename)
    add(path, promotion("e", "d"), head)
    assert steps == ["mode", "file", "rename", "dir"]
    assert path.stat().st_mode & 0o777 == 0o640


@pytest.mark.parametrize("outcome", ["succeeds", "fails"])
def test_append_only_ever_removes_its_own_staging_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, outcome: str
) -> None:
    """Every name the append tries first is taken: by a real ledger, a symlink and debris."""
    path = tmp_path / "ledger"
    head = build(path)[-1]
    ledger, link, debris = (tmp_path / f".promotion-ledger-{t}.tmp" for t in ("1", "2", "3"))
    other_head = build(ledger, "xy")[-1]
    link.symlink_to(tmp_path / "victim")
    (tmp_path / "victim").write_text("keep")
    debris.write_text("half a led")
    # The name used before staging files were unique.
    build(tmp_path / ".ledger.append", "z")
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir() if p != path}

    tokens = iter("1234")

    def token(_size: int) -> str:
        return next(tokens)

    def fail(*_args: object, **_kwargs: object) -> None:
        raise OSError("disk")

    with monkeypatch.context() as patch:
        patch.setattr(pl.secrets, "token_hex", token)
        if outcome == "fails":
            patch.setattr(pl.os, "replace", fail)
            with pytest.raises(OSError, match="disk"):
                add(path, promotion("e", "d"), head)
        else:
            head = add(path, promotion("e", "d"), head)
    assert next(tokens, None) is None
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir() if p != path} == before
    assert link.is_symlink()
    assert check(ledger, other_head).head == other_head
    assert check(path, head).head == head


def test_staging_never_uses_the_ledgers_own_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / ".promotion-ledger-a.tmp"
    tokens = iter("ab")
    real_replace = os.replace
    renamed: list[str] = []

    def token(_size: int) -> str:
        return next(tokens)

    def rename(src: str, dst: str, *, src_dir_fd: int, dst_dir_fd: int) -> None:
        assert not path.exists()
        renamed.append(src)
        real_replace(src, dst, src_dir_fd=src_dir_fd, dst_dir_fd=dst_dir_fd)

    monkeypatch.setattr(pl.secrets, "token_hex", token)
    monkeypatch.setattr(pl.os, "replace", rename)
    head = add(path, promotion("a", None), None)
    assert renamed == [".promotion-ledger-b.tmp"]
    assert check(path, head).head == head
    assert os.listdir(tmp_path) == [path.name]


@pytest.mark.parametrize("absolute", [True, False], ids=["absolute", "relative"])
@pytest.mark.parametrize("ending", ["/", "//", "/.", "/./"])
def test_directory_only_paths_are_refused(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    ending: str,
    absolute: bool,
) -> None:
    head = build(tmp_path / "ledger")[-1]
    before = (tmp_path / "ledger").read_bytes()
    monkeypatch.chdir(tmp_path)
    prefix = f"{tmp_path}/" if absolute else ""
    existing, new = f"{prefix}ledger{ending}", f"{prefix}new{ending}"
    refused = {"status": "unreadable", "entry": None, "reason": "path_names_a_directory"}

    for call in (
        lambda: append_entry(
            new, promotion("a", None), ledger_id=ID, loop=Loop.POLICY, trusted_head=None
        ),
        lambda: append_entry(
            existing, promotion("e", "d"), ledger_id=ID, loop=Loop.POLICY, trusted_head=head
        ),
        lambda: verify_ledger(existing, ledger_id=ID, loop=Loop.POLICY, trusted_head=head),
    ):
        with pytest.raises(LedgerUnreadable) as caught:
            call()
        assert caught.value.reason is Reason.DIRECTORY_PATH
    assert cli(capsys, existing, head) == (4, refused)
    assert cli(capsys, new, None) == (4, refused)

    assert os.listdir(tmp_path) == ["ledger"]
    assert (tmp_path / "ledger").read_bytes() == before


def test_paths_without_a_file_name_are_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    for path in ("", ".", "/", "./", Path(), Path("/")):
        with pytest.raises(LedgerUnreadable) as caught:
            append_entry(
                path, promotion("a", None), ledger_id=ID, loop=Loop.POLICY, trusted_head=None
            )
        assert caught.value.reason is Reason.DIRECTORY_PATH
        assert cli(capsys, str(path), None)[0] == 4
    assert os.listdir(tmp_path) == []


def test_dot_slash_file_names_still_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    head = None
    for new, old in (("a", None), ("b", "a")):
        head = append_entry(
            "./ledger", promotion(new, old), ledger_id=ID, loop=Loop.POLICY, trusted_head=head
        )
    assert os.listdir(tmp_path) == ["ledger"]
    assert cli(capsys, "./ledger", head)[0] == 0
    assert cli(capsys, f"{tmp_path}/.//ledger", head)[0] == 0


def test_parent_references_are_refused_not_collapsed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "ledger"
    head = build(path)[-1]
    before = path.read_bytes()
    (tmp_path / "sub" / "deep").mkdir(parents=True)
    (tmp_path / "sym").symlink_to(tmp_path / "sub" / "deep")
    monkeypatch.chdir(tmp_path / "sub")
    # The first really names sub/ledger, which does not exist. Collapsing it gives ``path``.
    for name in (f"{tmp_path}/sym/../ledger", f"{tmp_path}/sub/../ledger", "../ledger", ".."):
        for target in (name, Path(name)):
            for call in (
                lambda t=target: verify_ledger(
                    t, ledger_id=ID, loop=Loop.POLICY, trusted_head=head
                ),
                lambda t=target: append_entry(
                    t, promotion("e", "d"), ledger_id=ID, loop=Loop.POLICY, trusted_head=head
                ),
                lambda t=target: append_entry(
                    t, promotion("a", None), ledger_id=ID, loop=Loop.POLICY, trusted_head=None
                ),
            ):
                with pytest.raises(LedgerUnreadable) as caught:
                    call()
                assert caught.value.reason is Reason.PARENT_REFERENCE
    assert path.read_bytes() == before
    assert sorted(p.name for p in tmp_path.rglob("*")) == ["deep", "ledger", "sub", "sym"]
    # A plain relative path, and a name that only contains dots, still work.
    monkeypatch.chdir(tmp_path)
    assert check(Path("ledger"), head).head == head
    build(tmp_path / "..ledger", "a")


@pytest.mark.parametrize("first", [True, False], ids=["first-append", "later-append"])
def test_failed_directory_sync_leaves_the_new_entry_and_a_retry_adds_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, first: bool
) -> None:
    path = tmp_path / "ledger"
    head = None if first else build(path)[-1]
    draft = promotion("a", None) if first else promotion("e", "d")
    real_fsync = os.fsync

    def fsync(fd: int) -> None:
        if os.path.isdir(f"/proc/self/fd/{fd}"):
            raise OSError("disk")
        real_fsync(fd)

    with monkeypatch.context() as patch:
        patch.setattr(pl.os, "fsync", fsync)
        with pytest.raises(OSError, match="disk"):
            add(path, draft, head)
    # The documented recovery: look for this decision after the last trusted head.
    new = check(path, head).entries[head.count if head else 0 :]
    assert [entry.decision_sha256 for entry in new] == [draft.decision_sha256]
    assert refusal(path, draft, head) is (Reason.EXISTS if first else Reason.PREVIOUS_ARTIFACT)
    assert os.listdir(tmp_path) == ["ledger"]


WORKER = """
import hashlib, sys
from datetime import UTC, datetime
from pathlib import Path
from swarmlab.rsi.promotion_ledger import *

path, name, mode = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
h = lambda text: hashlib.sha256(text.encode()).hexdigest()
where = {"ledger_id": "policy-main", "loop": Loop.POLICY}
print("ready", flush=True)
sys.stdin.readline()
while True:
    head = previous = None
    if mode == "extend":
        report = verify_ledger(path, trusted_head=None, **where)
        head, previous = report.head, report.entries[-1].artifact_sha256
    draft = EntryDraft(
        kind=EntryKind.PROMOTION, artifact_sha256=h(name), previous_artifact_sha256=previous,
        holdout_receipt_sha256=h("receipt-" + name), decision_sha256=h("decision-" + name),
        rights_lane="green", recorded_at=datetime(2026, 12, 24, tzinfo=UTC),
    )
    try:
        print(append_entry(path, draft, trusted_head=head, **where))
    except EntryRefused as exc:
        if exc.reason is Reason.PREVIOUS_ARTIFACT:
            continue  # another process got there first
        print(exc.reason.value)
    break
"""


def start_workers(path: Path, names: list[str], mode: str) -> list[subprocess.Popen[str]]:
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "PYTHONDONTWRITEBYTECODE": "1"}
    workers = [
        subprocess.Popen(
            [sys.executable, "-c", WORKER, str(path), name, mode],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            env=env,
        )
        for name in names
    ]
    for worker in workers:
        assert worker.stdout is not None
        assert worker.stdout.readline() == "ready\n"
    return workers


@pytest.mark.slow
def test_concurrent_processes_never_fork_or_lose_an_entry(tmp_path: Path) -> None:
    path = tmp_path / "ledger"
    creators = start_workers(path, [f"new{i}" for i in range(4)], "create")
    for worker in creators:
        assert worker.stdin is not None
        worker.stdin.write("\n")
        worker.stdin.flush()
    outcomes = [worker.communicate(timeout=60)[0].strip() for worker in creators]
    assert outcomes.count(Reason.EXISTS.value) == 3
    first = check(path).head
    assert str(first) in outcomes

    names = [f"next{i}" for i in range(6)]
    writers = start_workers(path, names, "extend")
    for worker in writers:
        assert worker.stdin is not None
        worker.stdin.write("\n")
        worker.stdin.flush()
    heads = {worker.communicate(timeout=60)[0].strip() for worker in writers}
    entries = check(path, first).entries
    assert {e.artifact_sha256 for e in entries[1:]} == {h(name) for name in names}
    # Every head handed to a writer is on the one surviving chain.
    assert heads == {f"{e.sequence}:{e.entry_digest}" for e in entries[1:]}


@pytest.mark.slow
def test_append_waits_for_the_lock(tmp_path: Path) -> None:
    path = tmp_path / "ledger"
    build(path)
    before = path.read_bytes()
    lock = os.open(tmp_path, os.O_RDONLY)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX)
        (worker,) = start_workers(path, ["e"], "extend")
        assert worker.stdin is not None
        worker.stdin.write("\n")
        worker.stdin.flush()
        with pytest.raises(subprocess.TimeoutExpired):
            worker.wait(timeout=1)
        assert path.read_bytes() == before
    finally:
        os.close(lock)
    assert worker.communicate(timeout=60)[0].startswith("5:")
    assert len(check(path).entries) == 5


# Offline verifier

CLI = run_path(str(SCRIPT))
cli_main = cast(Callable[[list[str]], int], CLI["main"])


def cli(
    capsys: pytest.CaptureFixture[str], path: Path | str, head: LedgerHead | None, *extra: str
) -> tuple[int, Json]:
    args = [str(path), "--ledger-id", ID, "--loop", "loop1_policy", *extra]
    if head is not None:
        args += ["--trusted-head", str(head)]
    code = cli_main(args)
    captured = capsys.readouterr()
    assert captured.err == ""
    return code, cast(Json, json.loads(captured.out))


def test_cli_exit_codes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "ledger"
    heads = build(path)
    before = path.read_bytes()

    code, out = cli(capsys, path, heads[2])
    assert (code, out["status"], out["entries"], out["head"]) == (0, "verified", 4, str(heads[3]))
    assert out["entries_after_trusted_head"] == 1

    code, out = cli(capsys, path, None)
    assert (code, out["status"]) == (3, "unanchored")
    assert "not checked" in cast(str, out["note"])

    save(path, load(path)[:2])
    code, out = cli(capsys, path, heads[3])
    assert (code, out) == (
        1,
        {"status": "damaged", "entry": 3, "reason": "shorter_than_trusted_head"},
    )

    code, out = cli(capsys, f"{tmp_path}/x/../ledger", heads[3])
    assert (code, out["reason"]) == (4, "path_has_parent_reference")

    code, out = cli(capsys, tmp_path / "absent", heads[3])
    assert (code, out) == (4, {"status": "unreadable", "entry": None, "reason": "ledger_missing"})

    path.write_bytes(before)
    assert os.listdir(tmp_path) == ["ledger"]


@pytest.mark.parametrize(
    "extra",
    [
        ["--trusted-head", "/x/LEAKED"],
        ["--ledger-id", "/x/LEAKED"],
        ["--loop", "/x/LEAKED"],
        ["/x/LEAKED"],
        ["--LEAKED=/x/LEAKED"],
        ["--loop"],
    ],
)
def test_cli_usage_errors_are_fixed_text(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], extra: list[str]
) -> None:
    path = tmp_path / "LEAKED"
    build(path)
    with pytest.raises(SystemExit) as caught:
        cli_main([str(path), "--ledger-id", ID, "--loop", "loop1_policy", *extra])
    assert caught.value.code == 2
    captured = capsys.readouterr()
    assert (captured.out, captured.err) == ("", CLI["USAGE_ERROR"])
    assert "LEAKED" not in captured.err


def test_cli_never_prints_ledger_content(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "ledger"
    build(path)
    records = load(path)
    for changed in ({"rights_lane": "LEAKED"}, {"LEAKED": 1}, {"recorded_at": "LEAKED"}):
        save(path, [seal({**records[0], **changed}), *records[1:]])
        assert cli_main([str(path), "--ledger-id", ID, "--loop", "loop1_policy"]) == 1
        captured = capsys.readouterr()
        assert "LEAKED" not in captured.out + captured.err


def test_cli_help_lists_every_exit_code(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as caught:
        cli_main(["--help"])
    assert caught.value.code == 0
    text = capsys.readouterr().out
    names = ("VERIFIED", "DAMAGED", "USAGE", "UNANCHORED", "UNREADABLE")
    codes = [cast(int, CLI[f"EXIT_{name}"]) for name in names]
    assert codes == [0, 1, 2, 3, 4]
    for name, code in zip(names, codes, strict=True):
        assert f"  {code}  {name.lower()}: " in text


@pytest.mark.slow
def test_cli_runs_as_a_script(tmp_path: Path) -> None:
    path = tmp_path / "ledger"
    head = build(path)[-1]
    args = [sys.executable, "-B", str(SCRIPT), str(path), "--ledger-id", ID]
    done = subprocess.run(
        [*args, "--loop", "loop1_policy", "--trusted-head", str(head)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert (done.returncode, done.stderr) == (0, "")
    assert cast(Json, json.loads(done.stdout))["status"] == "verified"
