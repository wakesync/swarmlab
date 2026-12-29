"""Arena board signing: admission, wire format, tampering and the command line."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import random
import shlex
import subprocess
import sys
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import pytest

from swarmlab.adapters import algo_opt_pack, cpu_perf_regression, oss_ticket_pack, rust_perf_pack
from swarmlab.adapters import yukon_commit_golf as golf
from swarmlab.adapters import yukon_proximity_prize as prize
from swarmlab.adapters.dafny_bench import build_dafny_problem_spec, list_dafny_repair_tasks
from swarmlab.adapters.flashprove import build_flashprove_cpu_verifier_problem
from swarmlab.adapters.flashprove2 import FP2_PACKS, build_fp2_problem
from swarmlab.adapters.lean4_bench import build_lean4_problem_spec, list_lean4_proof_tasks
from swarmlab.adapters.yukon_consensus_fast import build_yukon_consensus_fast_problem
from swarmlab.cluster.ed25519 import keypair_from_seed
from swarmlab.contracts import (
    Attempt,
    EvidenceLevel,
    MetricDirection,
    ModelInfo,
    ProblemSpec,
    SandboxKind,
    Verdict,
    VerificationReceipt,
    canonical_json,
    canonical_json_bytes,
    compute_attempt_id,
    sha256_text,
)
from swarmlab.contracts.models import HostTelemetry
from swarmlab.mcp import board_signer as bs
from swarmlab.mcp import join_cli
from swarmlab.telemetry import arena_board_verifier as reader
from witness_signing import WITNESS_KEY, seal, sign_receipt

ROOT = Path(__file__).resolve().parents[1]
PROBLEMS = ROOT / "problems"
SCRIPT = ROOT / "scripts" / "sign_arena_board.py"
SEED = b"\x2a" * 32
BOARD_KEY = keypair_from_seed(SEED)
OTHER_KEY = keypair_from_seed(b"\x2b" * 32)
WITNESS = (WITNESS_KEY.public_key_hex,)
FAST = "fp2-proved-fast-cpu"
GPU = "fp2-gpu-prover-h100"
PRIZE = "yukon-proximity-prize"
DAFNY = "dafny-repair-mini"
NOW = 1_798_200_000  # 2026-12-25


def _attempt(problem: ProblemSpec, name: str) -> Attempt:
    draft = Attempt(
        attempt_id="0" * 64,
        problem_id=problem.problem_id,
        base_sha=problem.base_sha,
        contributor_id="tester",
        model=ModelInfo(family="test", model_name="test"),
        hypothesis="h",
        patch_diff=f"SECRET-PATCH-TEXT {name}",
        created_at=datetime(2026, 12, 24, tzinfo=UTC),
    )
    return draft.model_copy(update={"attempt_id": compute_attempt_id(draft)})


def _receipt(
    problem: ProblemSpec, metric: float = 1.0, name: str = "a", **changes: Any
) -> VerificationReceipt:
    key = changes.pop("key", WITNESS_KEY)
    attempt = _attempt(problem, name)
    fields: dict[str, Any] = {
        "receipt_id": "0" * 64,
        "attempt_id": attempt.attempt_id,
        "problem_id": problem.problem_id,
        "verdict": Verdict.PASS,
        "metric_value": metric,
        "metrics": {problem.verifier.metric_key: metric},
        "evidence_level": EvidenceLevel.VERIFIED_ORACLE,
        "sandbox_kind": SandboxKind.OPENSWARM_FIRECRACKER,
        "security_acceptance": True,
        "stdout_sha256": "1" * 64,
        "stderr_sha256": "2" * 64,
        "duration_seconds": 1.0,
        "environment_digest": "e" * 64,
        "replayed_from_base_sha": problem.base_sha,
        "verified_at": datetime(2026, 12, 24, tzinfo=UTC),
        **changes,
    }
    run = sha256_text(f"{problem.problem_id} {name}")[:32]
    return sign_receipt(
        VerificationReceipt(**fields), problem, attempt, key=key, nonce=run, run_id=f"run-{run}"
    )


def _pin(problem: ProblemSpec) -> bs.ProblemPin:
    return bs.ProblemPin(
        problem_id=problem.problem_id,
        direction=problem.verifier.direction,
        command_sha256=sha256_text(shlex.join(problem.verifier.command)),
        base_sha=problem.base_sha,
    )


def _board(
    pack: str, *receipts: VerificationReceipt | bs.ArenaRow, **changes: Any
) -> bs.SignedArenaSnapshot:
    rows = [r if isinstance(r, bs.ArenaRow) else bs.ArenaRow(r, "Player-1") for r in receipts]
    options: dict[str, Any] = {
        "pins": bs.load_pack_pins(PROBLEMS / pack),
        "key": BOARD_KEY,
        "trusted_witness_pubkeys": WITNESS,
        "snapshot_time": NOW,
        **changes,
    }
    return bs.sign_snapshot(rows, **options)


def _ok(snapshot: Any, **changes: Any) -> bool:
    options: dict[str, Any] = {
        "public_key_hex": BOARD_KEY.public_key_hex,
        "trusted_witness_pubkeys": WITNESS,
        **changes,
    }
    return bs.verify_signed_snapshot(snapshot, **options)


def _wire(snapshot: bs.SignedArenaSnapshot) -> bytes:
    return canonical_json_bytes(snapshot.model_dump(mode="json"))


def _reader_pins(pack: str, *problems: str) -> list[reader.Pin]:
    """Pins as an independent reader derives them: from the raw files, not from the signer."""
    lock = hashlib.sha256((PROBLEMS / pack / "lock.json").read_bytes()).hexdigest()
    manifest = PROBLEMS / pack / "manifest.json"
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest() if manifest.exists() else lock
    return [
        reader.Pin(
            pack_id=pack,
            problem_id=name,
            pack_sha256=digest,
            lock_sha256=lock,
            direction=bs.PUBLIC_PACKS[pack][name].direction,
        )
        for name in problems
    ]


def _read(data: bytes, pack: str, *problems: str) -> dict[str, Any]:
    """Verify with the merged offline verifier and return its public board."""
    board = reader.verify_board(
        data,
        trusted_keys=[BOARD_KEY.public_key, WITNESS_KEY.public_key],
        pins=_reader_pins(pack, *problems),
        evidence_floor=EvidenceLevel.VERIFIED_ORACLE,
        minimum_time=NOW,
        maximum_time=NOW,
    )
    return json.loads(board)


def _row(good: VerificationReceipt, /, **changes: Any) -> dict[str, Any]:
    return {"receipt": good.model_dump(mode="json"), "contributor": "Player-1", **changes}


@pytest.fixture(scope="module")
def fast() -> ProblemSpec:
    return build_fp2_problem(FAST)


@pytest.fixture(scope="module")
def good(fast: ProblemSpec) -> VerificationReceipt:
    return _receipt(fast)


@pytest.fixture(scope="module")
def board(fast: ProblemSpec, good: VerificationReceipt) -> dict[str, Any]:
    """A signed two-entry snapshot as plain JSON."""
    snapshot = _board(FAST, good, _receipt(fast, 2.0, "b"))
    assert _ok(snapshot)
    return json.loads(canonical_json(snapshot.model_dump(mode="json")))


# --- registry ---------------------------------------------------------------


def test_registry_matches_the_real_packs() -> None:
    fixed = [
        *((name, build_fp2_problem(name)) for name in FP2_PACKS),
        *(
            (golf.PACK_ID, golf.build_yukon_commit_golf_problem(t.track_name))
            for t in golf.list_tracks()
        ),
        *((PRIZE, prize.build_yukon_proximity_prize_problem(t.name)) for t in prize.list_tracks()),
        ("yukon-consensus-fast", build_yukon_consensus_fast_problem()),
    ]
    expected: dict[str, dict[str, bs.PublicProblem]] = {}
    for pack, spec in fixed:
        pin = _pin(spec)
        expected.setdefault(pack, {})[spec.problem_id] = bs.PublicProblem(
            pin.direction, pin.command_sha256, pin.base_sha
        )
    flash = build_flashprove_cpu_verifier_problem(base_sha="0" * 40)
    unpinned = [
        ("flashprove", flash),
        *((DAFNY, build_dafny_problem_spec(t)) for t in list_dafny_repair_tasks("train")),
        *(
            ("lean4-proof-mini", build_lean4_problem_spec(t))
            for t in list_lean4_proof_tasks("train")
        ),
    ]
    for pack, spec in unpinned:
        expected.setdefault(pack, {})[spec.problem_id] = bs.PublicProblem(spec.verifier.direction)
    gyms = {
        "algo-opt-pack-v1": [t.task_id for t in algo_opt_pack.load_tasks("train")],
        "cpu-perf-regression-v1": [t.task_id for t in cpu_perf_regression.list_tasks("train")],
        "oss-ticket-pack-v1": list(oss_ticket_pack.TRAIN),
        "rust-perf-pack-v1": [t.task_id for t in rust_perf_pack.list_tasks()],
    }
    for pack, names in gyms.items():
        expected[pack] = {
            f"{pack}:{name}": bs.PublicProblem(MetricDirection.MAXIMIZE) for name in names
        }
    assert {pack: dict(problems) for pack, problems in bs.PUBLIC_PACKS.items()} == expected
    # Synthetic fixtures, not public arena packs.
    unpublished = {"asr-turn-taking-pack-v1", "turn-endpoint-v1"}
    inventory = {path.name for path in PROBLEMS.iterdir()}
    assert unpublished <= inventory
    assert set(bs.PUBLIC_PACKS) == inventory - unpublished


@pytest.mark.parametrize("pack", sorted(bs.PUBLIC_PACKS))
def test_signed_snapshot_passes_the_offline_verifier(pack: str, tmp_path: Path) -> None:
    """End to end: sign_snapshot, write_snapshot, then the merged verify_board."""
    problem_id, public = next(iter(bs.PUBLIC_PACKS[pack].items()))
    problem = build_fp2_problem(FAST).model_copy(update={"problem_id": problem_id})
    pins: list[bs.ProblemPin] = []
    if public.command_sha256 is None:
        pins = [_pin(problem).model_copy(update={"direction": public.direction})]
    elif pack in FP2_PACKS:
        problem = build_fp2_problem(pack)
    elif pack == golf.PACK_ID:
        problem = golf.build_yukon_commit_golf_problem()
    elif pack == PRIZE:
        problem = prize.build_yukon_proximity_prize_problem()
    else:
        problem = build_yukon_consensus_fast_problem()
    receipts = [_receipt(problem, m, str(m)) for m in (2.0, 1.0, 3.0)]
    snapshot = _board(pack, *receipts, problem_pins=pins)
    assert _ok(snapshot, expected_pins=bs.load_pack_pins(PROBLEMS / pack), problem_pins=pins)
    assert _ok(snapshot, problem_pins=pins)
    assert _ok(snapshot) is (not pins)

    out = tmp_path / "board.json"
    bs.write_snapshot(out, snapshot)
    public_board = _read(out.read_bytes(), pack, problem_id)
    assert (public_board["count"], public_board["snapshot_time"]) == (3, NOW)
    metrics = [row["metric"] for row in public_board["rows"]]
    assert metrics == sorted(metrics, reverse=public.direction is MetricDirection.MAXIMIZE)
    assert [row["rank"] for row in public_board["rows"]] == [1, 2, 3]
    assert {row["contributor"] for row in public_board["rows"]} == {"Player-1"}


@pytest.mark.parametrize(
    "bad_problem_id",
    [
        "",
        ":",
        ":a",
        "a:",
        "a::b",
        "a:../b",
        "a:..:b",
        "..:a",
        "a:..",
        "a..b",
        ".a",
        "a.",
        "a:.b",
        "a.:b",
        "a/b",
        "a:b/c",
        "a\\b",
        "a: b",
        "a:b\n",
        "a:\x00b",
        "a:\x1b[31m",
        "Algo:Task",
        "a:" + "x" * 127,
    ],
)
def test_malformed_problem_ids_are_refused_by_signer_and_verifier(
    bad_problem_id: str, fast: ProblemSpec, good: VerificationReceipt
) -> None:
    lock = hashlib.sha256((PROBLEMS / FAST / "lock.json").read_bytes()).hexdigest()
    with pytest.raises(ValueError):
        reader.Pin(
            pack_id=FAST,
            problem_id=bad_problem_id,
            pack_sha256=lock,
            lock_sha256=lock,
            direction=MetricDirection.MAXIMIZE,
        )
    with pytest.raises(ValueError):
        bs.ProblemPin(
            problem_id=bad_problem_id,
            direction=MetricDirection.MAXIMIZE,
            command_sha256=sha256_text(shlex.join(fast.verifier.command)),
            base_sha=fast.base_sha,
        )
    assert not bs._is_valid_wire_problem_id(bad_problem_id)
    if bad_problem_id:
        receipt = seal(good.model_copy(update={"problem_id": bad_problem_id}))
        with pytest.raises(bs.BoardSignerError, match="cannot carry") as caught:
            _board(FAST, receipt)
        assert str(caught.value).isprintable()
        assert bad_problem_id not in str(caught.value)
    assert (
        len(bad_problem_id) == 0
        or len(bad_problem_id) > 128
        or join_cli._BOARD_PROBLEM_ID_RE.fullmatch(bad_problem_id) is None
    )


def test_colon_problem_id_length_boundary(fast: ProblemSpec) -> None:
    at_cap = "a:" + "x" * 126
    assert len(at_cap) == 128
    assert bs._is_valid_wire_problem_id(at_cap)
    bs.ProblemPin(
        problem_id=at_cap,
        direction=MetricDirection.MAXIMIZE,
        command_sha256=sha256_text(shlex.join(fast.verifier.command)),
        base_sha=fast.base_sha,
    )
    lock = hashlib.sha256((PROBLEMS / FAST / "lock.json").read_bytes()).hexdigest()
    reader.Pin(
        pack_id=FAST,
        problem_id=at_cap,
        pack_sha256=lock,
        lock_sha256=lock,
        direction=MetricDirection.MAXIMIZE,
    )
    assert join_cli._BOARD_PROBLEM_ID_RE.fullmatch(at_cap) is not None


@pytest.mark.parametrize(
    ("pack", "primary_id", "secondary_id"),
    [
        (
            "cpu-perf-regression-v1",
            "cpu-perf-regression-v1:ledger",
            "cpu-perf-regression-v1:postings",
        ),
        ("algo-opt-pack-v1", "algo-opt-pack-v1:suffix_match", "algo-opt-pack-v1:graph_scc"),
        ("oss-ticket-pack-v1", "oss-ticket-pack-v1:query", "oss-ticket-pack-v1:release"),
        ("rust-perf-pack-v1", "rust-perf-pack-v1:parents", "rust-perf-pack-v1:scan"),
    ],
)
def test_colon_packs_end_to_end_signer_verifier_and_join_cli(
    pack: str,
    primary_id: str,
    secondary_id: str,
    fast: ProblemSpec,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Full 3-layer interop: board_signer -> verify_board -> join_cli status --problem-pin."""
    primary_spec = fast.model_copy(
        update={
            "problem_id": primary_id,
            "verifier": fast.verifier.model_copy(update={"direction": MetricDirection.MAXIMIZE}),
        }
    )
    secondary_spec = fast.model_copy(
        update={
            "problem_id": secondary_id,
            "verifier": fast.verifier.model_copy(update={"direction": MetricDirection.MAXIMIZE}),
        }
    )
    rows = [
        bs.ArenaRow(_receipt(primary_spec, 1.5, "p1"), "Player-1"),
        bs.ArenaRow(_receipt(primary_spec, 4.25, "p2"), "Player-2"),
        bs.ArenaRow(_receipt(secondary_spec, 9.0, "s1"), "Player-3"),
    ]
    pins = [_pin(primary_spec), _pin(secondary_spec)]
    snapshot = _board(pack, *rows, problem_pins=pins)
    assert _ok(snapshot, expected_pins=bs.load_pack_pins(PROBLEMS / pack), problem_pins=pins)

    out = tmp_path / f"{pack}-board.json"
    bs.write_snapshot(out, snapshot)

    # Layer 2: offline verifier accepts the signed board with colon-ID pins.
    public_board = _read(out.read_bytes(), pack, primary_id, secondary_id)
    assert public_board["version"] == "arena-board-v1"
    assert public_board["count"] == 3
    primary_rows = [row for row in public_board["rows"] if row["problem_id"] == primary_id]
    assert [(row["rank"], row["metric"], row["contributor"]) for row in primary_rows] == [
        (1, 4.25, "Player-2"),
        (2, 1.5, "Player-1"),
    ]

    # Layer 3: join_cli status verifies the signed board and filters by --problem-pin.
    rc = join_cli.main(
        [
            "status",
            "--snapshot",
            str(out),
            "--board-pubkey",
            BOARD_KEY.public_key_hex,
            "--witness-pubkey",
            WITNESS_KEY.public_key_hex,
            "--problem-pin",
            primary_id,
            "--json",
        ]
    )
    data = json.loads(capsys.readouterr().out)
    assert rc == 0, data
    assert data["ok"] is True
    assert data["hill_id"] == primary_id
    assert data["pack_id"] == pack
    assert data["direction"] == "maximize"
    assert data["active_frontier_score"] == 4.25
    assert data["verified_receipt_count"] == 2
    assert data["signature_verified"] is True
    assert data["min_evidence_level"] == "verified_oracle"
    assert data["snapshot_sha256"] == public_board["snapshot_sha256"]

    # Pinning the secondary colon problem_id selects its receipt; omitting --problem-pin refuses.
    rc_sec = join_cli.main(
        [
            "status",
            "--snapshot",
            str(out),
            "--board-pubkey",
            BOARD_KEY.public_key_hex,
            "--witness-pubkey",
            WITNESS_KEY.public_key_hex,
            "--problem-pin",
            secondary_id,
            "--json",
        ]
    )
    sec_data = json.loads(capsys.readouterr().out)
    assert rc_sec == 0, sec_data
    assert sec_data["hill_id"] == secondary_id
    assert sec_data["active_frontier_score"] == 9.0
    assert sec_data["verified_receipt_count"] == 1

    rc_unpinned = join_cli.main(
        [
            "status",
            "--snapshot",
            str(out),
            "--board-pubkey",
            BOARD_KEY.public_key_hex,
            "--witness-pubkey",
            WITNESS_KEY.public_key_hex,
            "--json",
        ]
    )
    unpinned_data = json.loads(capsys.readouterr().out)
    assert rc_unpinned == 1
    assert unpinned_data["ok"] is False


def test_wire_format(board: dict[str, Any]) -> None:
    assert set(board) == {"version", "snapshot_time", "entries", "signature_hex"}
    assert (board["version"], board["snapshot_time"]) == ("arena-snapshot-v1", NOW)
    for entry in board["entries"]:
        assert set(entry) == {
            "track",
            "pack_id",
            "pack_sha256",
            "lock_sha256",
            "direction",
            "contributor",
            "receipt",
        }
        assert entry["track"] == "open_arena"
    ids = [entry["receipt"]["receipt_id"] for entry in board["entries"]]
    assert ids == sorted(ids)
    body = {name: value for name, value in board.items() if name != "signature_hex"}
    message = b"swarmlab:arena-snapshot:v1\0" + canonical_json_bytes(body)
    assert board["signature_hex"] == BOARD_KEY.sign(message).hex()
    assert reader.SNAPSHOT_DOMAIN == bs.SNAPSHOT_DOMAIN
    assert (reader.MAX_BYTES, reader.MAX_ENTRIES) == (bs.MAX_SNAPSHOT_BYTES, bs.MAX_ENTRIES)
    assert reader._RESTRICTED.pattern == bs._MARKER_RE.pattern
    assert reader._COUNTERS == bs._POOL_COUNTERS
    assert bs._WIRE_PROBLEM_ID_RE.pattern == reader.PROBLEM_ID_PATTERN
    assert join_cli._BOARD_PROBLEM_ID_RE.pattern == reader.PROBLEM_ID_PATTERN


def test_pack_pins_refuse_unknown_missing_or_linked_files(tmp_path: Path) -> None:
    pack = tmp_path / FAST
    pack.mkdir()
    with pytest.raises(bs.BoardSignerError):
        bs.load_pack_pins(pack)
    (pack / "lock.json").symlink_to(PROBLEMS / FAST / "lock.json")
    with pytest.raises(bs.BoardSignerError, match="symlink"):
        bs.load_pack_pins(pack)
    (pack / "lock.json").unlink()
    (pack / "lock.json").write_text("{}")
    pins = bs.load_pack_pins(pack)
    assert pins.pack_sha256 == pins.lock_sha256 == sha256_text("{}")
    (pack / "manifest.json").write_text("{ }")
    pins = bs.load_pack_pins(pack)
    assert (pins.pack_sha256, pins.lock_sha256) == (sha256_text("{ }"), sha256_text("{}"))
    (pack / "manifest.json").unlink()
    (pack / "manifest.json").symlink_to(tmp_path / "missing")
    with pytest.raises(bs.BoardSignerError, match="symlink"):
        bs.load_pack_pins(pack)
    (tmp_path / "private-pack").mkdir()
    with pytest.raises(bs.BoardSignerError, match="registered"):
        bs.load_pack_pins(tmp_path / "private-pack")


# --- admission --------------------------------------------------------------


@pytest.mark.parametrize(
    "changes",
    [
        {"key": OTHER_KEY},
        {"security_acceptance": False, "evidence_level": EvidenceLevel.LIMITED},
        {
            "sandbox_kind": SandboxKind.BWRAP,
            "security_acceptance": False,
            "evidence_level": EvidenceLevel.LIMITED,
        },
        {"allow_unsandboxed_reason": "dev"},
        {"verdict": Verdict.FAIL, "evidence_level": EvidenceLevel.UNTESTED},
        {"failure_reason": "odd"},
        {"replayed_from_base_sha": "a" * 40},
        {"environment_digest": "free text with spaces"},
        {"metrics": {"free text key": 1.0}},
        {"metrics": {"held_out_score": 1.0}},
        {"verified_at": datetime(2026, 12, 26, tzinfo=UTC)},
        {"duration_seconds": float("inf")},
    ],
    ids=lambda c: "-".join(c),
)
def test_untrusted_receipts_are_refused(fast: ProblemSpec, changes: dict[str, Any]) -> None:
    with pytest.raises(bs.BoardSignerError):
        _board(FAST, _receipt(fast, **changes))


def test_unsigned_edited_or_screening_receipts_are_refused(
    fast: ProblemSpec, good: VerificationReceipt
) -> None:
    unsigned = seal(good.model_copy(update={"signature_hex": None, "signer_pubkey_hex": None}))
    edited = seal(good.model_copy(update={"metric_value": 0.5}))
    stale_id = good.model_copy(update={"receipt_id": "f" * 64})
    screen = fast.model_copy(
        update={"verifier": fast.verifier.model_copy(update={"command": ("python3", "quick.py")})}
    )
    for bad in (unsigned, edited, stale_id, _receipt(screen)):
        with pytest.raises(bs.BoardSignerError):
            _board(FAST, good, bad)
    for keys in ((), (OTHER_KEY.public_key_hex,), ("zz",)):
        with pytest.raises(bs.BoardSignerError):
            _board(FAST, good, trusted_witness_pubkeys=keys)
    with pytest.raises(bs.BoardSignerError, match="empty"):
        _board(FAST)


def test_held_out_and_foreign_problems_are_refused(good: VerificationReceipt) -> None:
    held_out = build_dafny_problem_spec(list_dafny_repair_tasks("held_out")[0])
    with pytest.raises(bs.BoardSignerError, match="public problem"):
        _board(DAFNY, _receipt(held_out), problem_pins=[_pin(held_out)])
    with pytest.raises(bs.BoardSignerError, match="public problem"):
        _board(PRIZE, good)


def test_open_problems_need_one_consistent_pin() -> None:
    first, second = (build_dafny_problem_spec(t) for t in list_dafny_repair_tasks("train")[:2])
    receipt = _receipt(first)
    pin = _pin(first)
    wrong = pin.model_copy(update={"command_sha256": "0" * 64})
    flipped = pin.model_copy(update={"direction": MetricDirection.MINIMIZE})
    for pins in ([], [wrong], [flipped], [pin, wrong], [pin, _pin(second)]):
        with pytest.raises(bs.BoardSignerError):
            _board(DAFNY, receipt, problem_pins=pins)
    snapshot = _board(DAFNY, receipt, problem_pins=[pin, pin])
    assert _ok(snapshot, problem_pins=[pin])
    for pins in ([], [wrong], [flipped], [pin, _pin(second)]):
        assert not _ok(snapshot, problem_pins=pins)


def test_registry_pin_cannot_be_overridden(fast: ProblemSpec, good: VerificationReceipt) -> None:
    pin = _pin(fast).model_copy(update={"base_sha": "a" * 40})
    with pytest.raises(bs.BoardSignerError, match="contradicts"):
        _board(FAST, good, problem_pins=[pin])


@pytest.mark.parametrize(
    "labels",
    [
        {"held_out": True},
        {"heldOut": 1},
        {"never_train": True},
        {"quarantined": True},
        {"fork_quarantined": None},
        {"gym": True},
        {"split": "held_out"},
        {"split": "train"},
        {"visibility": "internal"},
        {"public": False},
        {"tags": ["loop2-gym"]},
        {"tags": [{"note": "never-train"}]},
        {"problem_pack": "flashprove"},
        {"note": "unknown field"},
    ],
    ids=str,
)
def test_firewall_refuses_labels(good: VerificationReceipt, labels: dict[str, Any]) -> None:
    row = _row(good)
    for raw in (
        {**row, **labels},
        {"receipts": [row], **labels},
        {**row, "receipt": {**row["receipt"], **labels}},
    ):
        with pytest.raises(bs.BoardSignerError):
            bs.parse_rows(json.dumps(raw), problem_pack=FAST)


def test_empty_held_out_pool_counters_are_the_only_exemption(fast: ProblemSpec) -> None:
    """FlashProve always reports these counters. The offline verifier has the same rule."""
    empty = {"heldout_used": 0.0, "heldout_pool_size": 0.0}
    receipt = _receipt(fast, metrics=empty)
    rows = bs.parse_rows(json.dumps(_row(receipt)), problem_pack=FAST)
    data = _wire(_board(FAST, *rows))
    assert b"heldout_used" in data
    assert _read(data, FAST, FAST)["count"] == 1

    for metrics in (
        {"heldout_used": 0.0},
        {"heldout_pool_size": 0.0},
        {**empty, "heldout_used": 1.0},
        {**empty, "heldout_pool_size": 3.0},
        {**empty, "heldout_score": 0.0},
        {"HELDOUT_USED": 0.0, "heldout_pool_size": 0.0},
    ):
        bad = _receipt(fast, metrics=metrics)
        with pytest.raises(bs.BoardSignerError, match="restricted"):
            bs.parse_rows(json.dumps(_row(bad)), problem_pack=FAST)
        with pytest.raises(bs.BoardSignerError, match="restricted"):
            _board(FAST, bad)
    row = _row(receipt)
    for raw in (
        {**row, **empty},
        {**row, "metrics": empty},
        {**row, "receipt": {**row["receipt"], **empty}},
        {**row, "receipt": {**row["receipt"], "metrics": {**empty, "heldout_used": False}}},
    ):
        with pytest.raises(bs.BoardSignerError, match="restricted"):
            bs.parse_rows(json.dumps(raw), problem_pack=FAST)
    text = json.dumps(row).replace('"heldout_used": 0.0', '"heldout_used": 1e-999')
    with pytest.raises(bs.BoardSignerError, match="malformed"):
        bs.parse_rows(text, problem_pack=FAST)


@pytest.mark.parametrize(
    "name",
    [
        "held-out",
        "heldOut",
        "myGym",
        "gym-7",
        "never-train-x",
        "hold-out",
        "do-not-train",
        "private",
    ],
)
def test_firewall_covers_rows_built_in_code(good: VerificationReceipt, name: str) -> None:
    with pytest.raises(bs.BoardSignerError, match="restricted label"):
        _board(FAST, bs.ArenaRow(good, name))
    # Also when the label sits in telemetry, which is dropped before publishing.
    telemetry = HostTelemetry(anomalies=(name,))
    with pytest.raises(bs.BoardSignerError, match="restricted label"):
        _board(FAST, good.model_copy(update={"host_telemetry": telemetry}))


@pytest.mark.parametrize("name", ["", "a b", "a_b", "<img>", "x" * 33, "-a", "a\n", "\u00e9"])
def test_contributor_must_be_a_narrow_handle(good: VerificationReceipt, name: str) -> None:
    with pytest.raises(bs.BoardSignerError, match="contributor"):
        _board(FAST, bs.ArenaRow(good, name))


HUGE = 10**400


@pytest.mark.parametrize(
    "field",
    ["timing_samples_s", "warmup_samples_s", "metric_value", "duration_seconds", "metrics"],
)
def test_numbers_too_large_for_a_float_are_refused(
    good: VerificationReceipt, board: dict[str, Any], field: str
) -> None:
    value: Any = {"timing_samples_s": [HUGE], "warmup_samples_s": [HUGE], "metrics": {"m": HUGE}}
    value = value.get(field, HUGE)
    row = _row(good)
    row["receipt"][field] = value
    with pytest.raises(bs.BoardSignerError, match="invalid row 1 receipt"):
        bs.parse_rows(json.dumps(row), problem_pack=FAST)
    edited = copy.deepcopy(board)
    edited["entries"][0]["receipt"][field] = value
    assert not _ok(edited)
    assert not _ok(json.dumps(edited))


HOSTILE_KEY = "\x1b[31mSecretCanary493\nPASS"


def test_diagnostics_never_quote_input_keys(
    good: VerificationReceipt, board: dict[str, Any]
) -> None:
    row = _row(good)
    receipt = row["receipt"]
    for raw in (
        {**row, HOSTILE_KEY: 1},
        {"receipts": [row], HOSTILE_KEY: 1},
        {**row, "receipt": {**receipt, HOSTILE_KEY: 1}},
        {**row, "receipt": {**receipt, "metrics": {HOSTILE_KEY: "x"}}},
        {**row, "receipt": {**receipt, "metadata": {HOSTILE_KEY: "x"}}},
        {**row, "receipt": {**receipt, "host_telemetry": {HOSTILE_KEY: "x"}}},
    ):
        with pytest.raises(bs.BoardSignerError) as caught:
            bs.parse_rows(json.dumps(raw), problem_pack=FAST)
        assert "Canary" not in str(caught.value) and str(caught.value).isprintable()
    for raw in ({**board, HOSTILE_KEY: 1}, {**board, "entries": [{HOSTILE_KEY: 1}]}):
        with pytest.raises(bs.BoardSignerError) as caught:
            bs.check_signed_snapshot(
                json.dumps(raw),
                public_key_hex=BOARD_KEY.public_key_hex,
                trusted_witness_pubkeys=WITNESS,
            )
        assert "Canary" not in str(caught.value) and str(caught.value).isprintable()


def test_row_formats(good: VerificationReceipt) -> None:
    row = _row(good)
    wrapped = {**row, "split": "public", "held_out": False, "problem_pack": FAST}
    expected = bs.ArenaRow(good, "Player-1")
    for text in (
        json.dumps(row),
        json.dumps([row]),
        json.dumps({"receipts": [wrapped], "public": True}, indent=1),
        json.dumps(row) + "\n",
    ):
        assert bs.parse_rows(text, problem_pack=FAST) == [expected]
    two = json.dumps(row) + "\n\n" + json.dumps(wrapped) + "\n"
    assert bs.parse_rows(two, problem_pack=FAST) == [expected] * 2
    text = json.dumps(row)
    for bad in (
        "",
        "[1]",
        '{"receipts": 1}',
        text + "\n{",
        text[:-1] + ', "contributor": "Player-1"}',
        json.dumps(row["receipt"]),
        json.dumps({**row, "contributor": 7}),
        text.replace('"metric_value": 1.0', '"metric_value": NaN'),
        text.replace('"metric_value": 1.0', '"metric_value": 1e999'),
        text.replace('"security_acceptance": true', '"security_acceptance": "true"'),
        "[" * 100_000,
    ):
        assert bad != text
        with pytest.raises(bs.BoardSignerError):
            bs.parse_rows(bad, problem_pack=FAST)


def test_nothing_private_reaches_the_snapshot(fast: ProblemSpec) -> None:
    telemetry = HostTelemetry(pmu_unavailable_reason="host-private-detail")
    text = canonical_json(_board(FAST, _receipt(fast, host_telemetry=telemetry)))
    assert "SECRET-PATCH-TEXT" not in text
    assert "host-private-detail" not in text
    assert SEED.hex() not in text


# --- determinism ------------------------------------------------------------


@pytest.mark.parametrize("pack", [FAST, GPU])
def test_signing_is_deterministic(pack: str) -> None:
    problem = build_fp2_problem(pack)
    receipts = [_receipt(problem, m, n) for m, n in ((2.0, "a"), (1.0, "b"), (3.0, "c"))]
    receipts += [_receipt(problem, 3.0 if pack == GPU else 1.0, "tie")]
    boards: set[bytes] = set()
    for seed in range(4):
        random.Random(seed).shuffle(receipts)
        boards.add(_wire(_board(pack, *receipts, receipts[0])))
    assert len(boards) == 1
    assert [row["rank"] for row in _read(boards.pop(), pack, pack)["rows"]] == [1, 1, 3, 4]


def test_one_board_can_hold_several_problems() -> None:
    specs = [build_dafny_problem_spec(t) for t in list_dafny_repair_tasks("train")[:2]]
    receipts = [_receipt(s, m, str(m)) for s in reversed(specs) for m in (0.5, 1.0)]
    # The same patch text on two problems is two results, as in the offline verifier.
    snapshot = _board(DAFNY, *receipts, problem_pins=[_pin(s) for s in specs])
    names = [spec.problem_id for spec in specs]
    rows = _read(_wire(snapshot), DAFNY, *names)["rows"]
    assert [(row["problem_id"], row["rank"], row["metric"]) for row in rows] == [
        (name, rank, metric) for name in names for rank, metric in ((1, 1.0), (2, 0.5))
    ]


def test_duplicates(fast: ProblemSpec, good: VerificationReceipt) -> None:
    assert len(_board(FAST, good, good).entries) == 1
    later = good.model_copy(update={"verified_at": datetime(2026, 12, 24, 1, tzinfo=UTC)})
    with pytest.raises(bs.BoardSignerError, match="conflicting"):
        _board(FAST, good, later)
    with pytest.raises(bs.BoardSignerError, match="conflicting"):
        _board(FAST, good, bs.ArenaRow(good, "Other"))
    # The Witness signature does not cover attempt_id, so this copy is still "signed".
    copied = seal(good.model_copy(update={"attempt_id": "c" * 64}))
    assert _ok(_board(FAST, copied))
    attempt = _attempt(fast, "a")
    replay = _receipt(fast, 2.0, "b")
    same_patch = sign_receipt(replay, fast, attempt)
    same_attempt = seal(replay.model_copy(update={"attempt_id": good.attempt_id}))
    same_nonce = sign_receipt(replay, fast, _attempt(fast, "b"), nonce=good.request_nonce)
    same_run = sign_receipt(replay, fast, _attempt(fast, "b"), run_id=good.run_id)
    for other in (copied, same_patch, same_attempt, same_nonce, same_run):
        assert _ok(_board(FAST, other))
        with pytest.raises(bs.BoardSignerError, match="backs several"):
            _board(FAST, good, other)


def test_entry_limit_is_checked_before_signatures(
    fast: ProblemSpec, monkeypatch: pytest.MonkeyPatch
) -> None:
    receipts = [_receipt(fast, float(n), str(n)) for n in range(1, 4)]
    real, checked = bs.verify_receipt_signature, 0

    def counting(*args: Any, **kwargs: Any) -> bool:
        nonlocal checked
        checked += 1
        return real(*args, **kwargs)

    monkeypatch.setattr(bs, "verify_receipt_signature", counting)
    monkeypatch.setattr(bs, "MAX_ENTRIES", 2)
    assert len(_board(FAST, *receipts[:2], receipts[0]).entries) == 2  # A copy is no entry.
    assert checked
    checked = 0
    with pytest.raises(bs.BoardSignerError, match="at most 2 receipts"):
        _board(FAST, *receipts)
    assert checked == 0


# --- tampering --------------------------------------------------------------


def _leaves(value: Any, path: tuple[str | int, ...] = ()) -> Iterator[tuple[str | int, ...]]:
    if value and isinstance(value, dict):
        for key, item in cast("dict[str, Any]", value).items():
            yield from _leaves(item, (*path, key))
    elif value and isinstance(value, list):
        for index, item in enumerate(cast("list[Any]", value)):
            yield from _leaves(item, (*path, index))
    else:
        yield path


def _changed(value: Any) -> Any:
    if isinstance(value, bool):
        return not value
    if isinstance(value, int | float):
        return value + 1
    if isinstance(value, str) and value:
        return ("1" if value[0] == "0" else "0") + value[1:]
    return "0" * 64


def _edit(record: Any, path: tuple[str | int, ...], change: Callable[[Any], Any]) -> Any:
    edited = copy.deepcopy(record)
    parent = edited
    for part in path[:-1]:
        parent = parent[part]
    parent[path[-1]] = change(parent[path[-1]])
    return edited


def _resign(raw: dict[str, Any]) -> dict[str, Any]:
    """Re-sign as a careless or dishonest holder of the real board key would."""
    body = {k: v for k, v in raw.items() if k != "signature_hex"}
    message = bs.SNAPSHOT_DOMAIN + b"\0" + canonical_json_bytes(body)
    return {**body, "signature_hex": BOARD_KEY.sign(message).hex()}


def test_every_snapshot_field_is_protected(board: dict[str, Any]) -> None:
    assert _ok(board)
    paths = list(_leaves(board))
    assert len(paths) > 60
    for path in paths:
        assert not _ok(_edit(board, path, _changed)), path
    for name in board:
        assert not _ok({k: v for k, v in board.items() if k != name}), name
    assert not _ok({**board, "extra": 1})
    assert not _ok({**board, "entries": board["entries"][:1]})


def test_a_signed_lie_is_still_refused(board: dict[str, Any]) -> None:
    """The board key alone cannot publish anything the receipts do not support."""
    assert _resign(board) == board
    swapped = copy.deepcopy(board)
    swapped["entries"].reverse()
    assert not _ok(_resign(swapped))
    unsigned = copy.deepcopy(board)
    receipt = unsigned["entries"][0]["receipt"]
    receipt["signature_hex"] = receipt["signer_pubkey_hex"] = None
    receipt["receipt_id"] = seal(VerificationReceipt.model_validate(receipt)).receipt_id
    assert not _ok(_resign(unsigned))
    unsigned["entries"].reverse()
    assert not _ok(_resign(unsigned))
    edits: list[tuple[tuple[str | int, ...], Any]] = [
        (("version",), "arena-snapshot-v2"),
        (("snapshot_time",), 0),
        (("snapshot_time",), -1),
        (("snapshot_time",), float(NOW)),
        (("snapshot_time",), "2026-12-25T00:00:00Z"),
        (("entries",), []),
        (("entries", 0, "track"), "gym"),
        (("entries", 0, "pack_id"), GPU),
        (("entries", 1, "lock_sha256"), "0" * 64),
        (("entries", 1, "pack_sha256"), "0" * 64),
        (("entries", 0, "direction"), "maximize"),
        (("entries", 0, "contributor"), "held-out"),
        (("entries", 0, "receipt", "metric_value"), 0.1),
        (("entries", 0, "receipt", "host_telemetry"), HostTelemetry().model_dump(mode="json")),
    ]
    for path, value in edits:
        assert not _ok(_resign(_edit(board, path, lambda _, new=value: new))), path


def test_keys_and_pack_versions_are_pinned(board: dict[str, Any]) -> None:
    body = {name: value for name, value in board.items() if name != "signature_hex"}
    crossed = BOARD_KEY.sign(b"swarmlab:other:v1\0" + canonical_json_bytes(body)).hex()
    assert not _ok({**board, "signature_hex": crossed})
    assert not _ok(board, public_key_hex=OTHER_KEY.public_key_hex)
    assert not _ok(board, public_key_hex="")
    assert not _ok(board, trusted_witness_pubkeys=(OTHER_KEY.public_key_hex,))
    assert not _ok(board, trusted_witness_pubkeys=())
    assert not _ok(board, trusted_witness_pubkeys=WITNESS[0])
    assert not _ok(board, expected_pins=bs.load_pack_pins(PROBLEMS / GPU))


@pytest.mark.parametrize("when", [-1, True, 1.5, 10**400, 253402300800])
def test_bad_snapshot_times_are_refused(good: VerificationReceipt, when: Any) -> None:
    with pytest.raises(bs.BoardSignerError):
        _board(FAST, good, snapshot_time=when)


def test_ambiguous_json_is_refused(board: dict[str, Any]) -> None:
    text = canonical_json(board)
    assert _ok(text)
    for old, new in (
        ('"track":"open_arena"', '"track":"open_arena","track":"open_arena"'),
        ('"metric_value":1.0', '"metric_value":NaN'),
        ('"metric_value":1.0', '"metric_value":Infinity'),
        ('"metric_value":1.0', '"metric_value":1e999'),
        ('"metric_value":1.0', '"metric_value":1'),
        ('"metric_value":1.0', '"metric_value":"1.0"'),
        ("2026-12-24T00:00:00Z", "2026-12-24T00:00:00+00:00"),
    ):
        assert old in text
        assert not _ok(text.replace(old, new, 1)), new
    for bad in ("", "[]", "null", "{}", "[" * 100_000):
        assert not _ok(bad)


def test_size_limit_applies_in_memory(
    good: VerificationReceipt, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot = _board(FAST, good)
    text = _wire(snapshot).decode()
    size = len(text.encode()) + 1  # The file ends with a newline.
    forms = (snapshot, snapshot.model_dump(mode="json"), text)
    monkeypatch.setattr(bs, "MAX_SNAPSHOT_BYTES", size)
    assert _board(FAST, good) == snapshot
    assert all(_ok(form) for form in forms)
    assert _ok(text + "\n")
    assert not _ok(text + "\n\n")
    monkeypatch.setattr(bs, "MAX_SNAPSHOT_BYTES", size - 1)
    with pytest.raises(bs.BoardSignerError, match="larger than"):
        _board(FAST, good)
    parsed: list[str] = []
    real_loads = bs.loads_strict

    def spy(source: str) -> object:
        parsed.append(source)
        return real_loads(source)

    monkeypatch.setattr(bs, "loads_strict", spy)
    for form in (*forms, text + "\n"):
        with pytest.raises(bs.BoardSignerError, match="larger than"):
            bs.check_signed_snapshot(
                form, public_key_hex=BOARD_KEY.public_key_hex, trusted_witness_pubkeys=WITNESS
            )
    assert parsed == []  # Oversized input is refused before it is parsed.
    monkeypatch.setattr(bs, "MAX_SNAPSHOT_BYTES", size)
    assert all(_ok(form) for form in forms)
    assert len(parsed) == len(forms)  # The spy does see input that fits.


# --- files ------------------------------------------------------------------


def _key_file(tmp_path: Path, data: bytes = SEED, mode: int = 0o600) -> Path:
    path = tmp_path / "board.seed"
    path.unlink(missing_ok=True)
    path.write_bytes(data)
    path.chmod(mode)
    return path


def test_signing_key_file(tmp_path: Path) -> None:
    assert bs.load_signing_key(_key_file(tmp_path)) == BOARD_KEY
    path = _key_file(tmp_path, SEED.hex().encode() + b"\n")
    assert bs.load_signing_key(path) == BOARD_KEY
    link = tmp_path / "link"
    link.symlink_to(path)
    fifo = tmp_path / "fifo"
    os.mkfifo(fifo, 0o600)
    for bad in (link, fifo, tmp_path, tmp_path / "missing"):
        with pytest.raises(bs.BoardSignerError):
            bs.load_signing_key(bad)
    for mode in (0o700, 0o400, 0o640, 0o604, 0o644, 0o4600):
        with pytest.raises(bs.BoardSignerError, match="0600"):
            bs.load_signing_key(_key_file(tmp_path, mode=mode))
    for data in (b"", SEED[:31], SEED + b"\x01", b"z" * 64, b"\xff" * 64):
        with pytest.raises(bs.BoardSignerError):
            bs.load_signing_key(_key_file(tmp_path, data))


def test_write_is_atomic_and_never_follows_links(
    tmp_path: Path, good: VerificationReceipt, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot = _board(FAST, good)
    out = tmp_path / "board.json"
    out.write_text("old")
    victim = tmp_path / "victim"
    victim.write_text("keep")
    link = tmp_path / "link"
    link.symlink_to(victim)
    linked_dir = tmp_path / "linked"
    linked_dir.symlink_to(tmp_path)
    for bad in (link, linked_dir / "board.json", tmp_path, tmp_path / "missing" / "x"):
        with pytest.raises(bs.BoardSignerError):
            bs.write_snapshot(bad, snapshot)
    assert victim.read_text() == "keep"

    def fail(*_args: object, **_kwargs: object) -> None:
        raise OSError(28, "disk full")

    before = sorted(p.name for p in tmp_path.iterdir())
    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", fail)
        with pytest.raises(bs.BoardSignerError, match="disk full"):
            bs.write_snapshot(out, snapshot)
    assert out.read_text() == "old"
    assert sorted(p.name for p in tmp_path.iterdir()) == before
    bs.write_snapshot(out, snapshot)
    assert _ok(out.read_text())
    assert sorted(p.name for p in tmp_path.iterdir()) == before


# --- command line -----------------------------------------------------------


def _run(*args: str | Path) -> subprocess.CompletedProcess[str]:
    done = subprocess.run(
        [sys.executable, "-B", str(SCRIPT), *map(str, args)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    output = done.stdout + done.stderr
    assert "Traceback" not in output
    assert SEED.hex() not in output
    return done


@pytest.mark.slow
@pytest.mark.parametrize("pack", [FAST, PRIZE])
def test_cli_round_trip(tmp_path: Path, pack: str) -> None:
    problem = (
        build_fp2_problem(FAST) if pack == FAST else prize.build_yukon_proximity_prize_problem()
    )
    receipts = tmp_path / "receipts.jsonl"
    rows = [json.dumps(_row(_receipt(problem, m, str(m)))) for m in (2.0, 1.0)]
    receipts.write_text("\n".join(rows))
    key = _key_file(tmp_path, SEED.hex().encode())
    out = tmp_path / "board.json"
    pack_dir = PROBLEMS / pack
    sign = ["sign-snapshot", "--pack-dir", pack_dir, "--receipts", receipts, "--signing-key", key]
    sign += ["--witness-public-key", WITNESS[0], "--snapshot-time", str(NOW), "--out"]
    done = _run(*sign, out)
    assert done.returncode == 0, done.stderr
    verify = ["verify-snapshot", "--snapshot", out, "--witness-public-key", WITNESS[0]]
    pinned = [*verify, "--public-key", BOARD_KEY.public_key_hex]
    done = _run(*pinned, "--pack-dir", pack_dir)
    assert (done.returncode, done.stdout[:4]) == (0, "PASS")
    assert _run(*verify, "--public-key", OTHER_KEY.public_key_hex).returncode == 1
    assert _run(*pinned, "--pack-dir", PROBLEMS / GPU).returncode == 1

    # The file the command line wrote is what the merged offline verifier reads.
    direction = bs.PUBLIC_PACKS[pack][pack].direction
    ranked = [row["metric"] for row in _read(out.read_bytes(), pack, pack)["rows"]]
    assert ranked == ([1.0, 2.0] if direction is MetricDirection.MINIMIZE else [2.0, 1.0])

    signed = out.read_text()
    out.write_text(signed.replace("Player-1", "Player-2", 1))
    assert _run(*pinned).returncode == 1
    out.write_text(signed)
    for mode in (0o644, 0o700):
        key.chmod(mode)
        assert _run(*sign, out).returncode == 1
    key.chmod(0o600)
    receipts.write_text(rows[0].replace('"pass"', '"fail"', 1))
    assert _run(*sign, out).returncode == 1
    assert _run(*sign, key).returncode == 1
    for inside in (
        pack_dir / "board.json",
        PROBLEMS / "board.json",
        PROBLEMS / "flashprove" / ".." / pack / "board.json",
        tmp_path / os.path.relpath(pack_dir, tmp_path) / "board.json",
        "//" + str(pack_dir.resolve()).lstrip("/") + "/board.json",
        "//" + str(PROBLEMS.resolve()).lstrip("/") + "/board.json",
    ):
        done = _run(*sign, inside)
        assert (done.returncode, "problems directory" in done.stderr) == (1, True)
        assert not Path(inside).exists()
    assert out.read_text() == signed
    assert key.read_text() == SEED.hex()


@pytest.mark.slow
def test_cli_refuses_hostile_rows_without_quoting_them(
    tmp_path: Path, good: VerificationReceipt
) -> None:
    receipts = tmp_path / "receipts.json"
    out = tmp_path / "board.json"
    args: list[str | Path] = ["sign-snapshot", "--pack-dir", PROBLEMS / FAST, "--out", out]
    args += ["--receipts", receipts, "--signing-key", _key_file(tmp_path)]
    args += ["--witness-public-key", WITNESS[0]]
    receipt = good.model_dump(mode="json")
    for changes in (
        {"timing_samples_s": [HUGE]},
        {"warmup_samples_s": [HUGE]},
        {"metric_value": HUGE},
        {"duration_seconds": HUGE},
        {HOSTILE_KEY: 1},
        {"metrics": {HOSTILE_KEY: "x"}},
    ):
        receipts.write_text(json.dumps(_row(good, receipt={**receipt, **changes})))
        done = _run(*args)
        assert (done.returncode, done.stdout) == (1, "")
        assert done.stderr.startswith("REFUSED: invalid row 1 receipt")
        assert "Canary" not in done.stderr and done.stderr.rstrip("\n").isprintable()
        assert not out.exists()


@pytest.mark.slow
def test_cli_problem_pin_and_bad_arguments(tmp_path: Path) -> None:
    problem = build_dafny_problem_spec(list_dafny_repair_tasks("train")[0])
    receipts = tmp_path / "receipts.json"
    receipts.write_text(json.dumps(_row(_receipt(problem))))
    pin = _pin(problem)
    args: list[str | Path] = ["sign-snapshot", "--pack-dir", PROBLEMS / DAFNY]
    args += ["--receipts", receipts, "--signing-key", _key_file(tmp_path)]
    args += ["--witness-public-key", WITNESS[0], "--out", tmp_path / "board.json"]
    args += ["--snapshot-time", str(NOW)]
    assert _run(*args).returncode == 1
    assert _run(*args, "--problem-pin", f"{problem.problem_id}=nope").returncode == 1
    good_pin = f"{problem.problem_id}={pin.command_sha256}:{pin.base_sha}"
    assert _run(*args, "--problem-pin", good_pin).returncode == 0
    verify = ["verify-snapshot", "--snapshot", tmp_path / "board.json"]
    verify += ["--public-key", BOARD_KEY.public_key_hex, "--witness-public-key", WITNESS[0]]
    assert _run(*verify).returncode == 1
    assert _run(*verify, "--problem-pin", good_pin).returncode == 0
    assert _run(*args, "--signing-seed", SEED.hex()).returncode == 2

    # Colon-scoped problem IDs also round-trip through sign_arena_board.py --problem-pin.
    colon_id = "cpu-perf-regression-v1:ledger"
    colon_problem = build_fp2_problem(FAST).model_copy(
        update={
            "problem_id": colon_id,
            "verifier": build_fp2_problem(FAST).verifier.model_copy(
                update={"direction": MetricDirection.MAXIMIZE}
            ),
        }
    )
    colon_receipts = tmp_path / "colon_receipts.json"
    colon_receipts.write_text(json.dumps(_row(_receipt(colon_problem, 3.5, "c1"))))
    colon_pin = _pin(colon_problem)
    colon_out = tmp_path / "colon_board.json"
    colon_args: list[str | Path] = [
        "sign-snapshot",
        "--pack-dir",
        PROBLEMS / "cpu-perf-regression-v1",
        "--receipts",
        colon_receipts,
        "--signing-key",
        _key_file(tmp_path),
        "--witness-public-key",
        WITNESS[0],
        "--out",
        colon_out,
        "--snapshot-time",
        str(NOW),
    ]
    colon_pin_arg = f"{colon_id}={colon_pin.command_sha256}:{colon_pin.base_sha}"
    done = _run(*colon_args, "--problem-pin", colon_pin_arg)
    assert done.returncode == 0, done.stderr
    colon_verify = [
        "verify-snapshot",
        "--snapshot",
        colon_out,
        "--public-key",
        BOARD_KEY.public_key_hex,
        "--witness-public-key",
        WITNESS[0],
        "--problem-pin",
        colon_pin_arg,
    ]
    assert _run(*colon_verify).returncode == 0
    assert _read(colon_out.read_bytes(), "cpu-perf-regression-v1", colon_id)["count"] == 1


@pytest.mark.slow
def test_cli_never_quotes_bad_arguments(tmp_path: Path) -> None:
    hostile = "\x1b[31mCanary"
    out = tmp_path / "board.json"
    sign: list[str | Path] = ["sign-snapshot", "--pack-dir", PROBLEMS / FAST, "--out", out]
    sign += ["--receipts", tmp_path / "none", "--signing-key", tmp_path / "none"]
    sign += ["--witness-public-key", WITNESS[0]]
    for when in (hostile, "Canary", "", "1_0", " 1", "1.0", "0x10", "\u0661", "9" * 5000):
        done = _run(*sign, f"--snapshot-time={when}")
        assert (done.returncode, done.stdout) == (1, "")
        assert done.stderr == "REFUSED: snapshot_time must be a base-10 integer\n"
    for args in (
        [hostile],
        [*sign, f"--help={hostile}"],
        [*sign, f"--{hostile}"],
        [*sign, hostile],
    ):
        done = _run(*args)
        assert (done.returncode, done.stdout) == (2, "")
        assert "Canary" not in done.stderr and "\x1b" not in done.stderr
    assert not out.exists()


@pytest.mark.slow
def test_cli_refuses_a_drifted_pack(tmp_path: Path, good: VerificationReceipt) -> None:
    pack = tmp_path / "problems" / FAST
    pack.mkdir(parents=True)
    lock = json.loads((PROBLEMS / FAST / "lock.json").read_text())
    (pack / "lock.json").write_text(json.dumps({**lock, "spec_sha256": "0" * 64}))
    receipts = tmp_path / "receipts.json"
    receipts.write_text(json.dumps(_row(good)))
    args: list[str | Path] = ["sign-snapshot", "--pack-dir", pack, "--receipts", receipts]
    args += ["--signing-key", _key_file(tmp_path), "--witness-public-key", WITNESS[0]]
    done = _run(*args, "--out", tmp_path / "board.json")
    assert done.returncode == 1
    assert "locks do not verify" in done.stderr
    assert not (tmp_path / "board.json").exists()
