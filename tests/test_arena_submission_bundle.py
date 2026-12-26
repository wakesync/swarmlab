"""Arena submission bundles: verdicts, agreement with the signer and reader, and tampering.

No writer produces a bundle yet. These bundles are synthetic: test keys sign the receipts with
the same contract helpers as the worker daemon.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
from collections.abc import Iterator
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, cast

import pytest

from swarmlab.adapters import oss_ticket_pack
from swarmlab.adapters import yukon_commit_golf as golf
from swarmlab.adapters import yukon_proximity_prize as prize
from swarmlab.adapters.dafny_bench import build_dafny_problem_spec, list_dafny_repair_tasks
from swarmlab.adapters.flashprove import build_flashprove_cpu_verifier_problem
from swarmlab.adapters.flashprove2 import FP2_PACKS, build_fp2_problem
from swarmlab.adapters.lean4_bench import build_lean4_problem_spec, list_lean4_proof_tasks
from swarmlab.adapters.yukon_consensus_fast import build_yukon_consensus_fast_problem
from swarmlab.contracts import (
    Attempt,
    EvidenceLevel,
    MetricDirection,
    ModelInfo,
    ProblemSpec,
    SandboxKind,
    Verdict,
    VerificationReceipt,
    canonical_json_bytes,
    sha256_text,
)
from swarmlab.contracts.ed25519 import keypair_from_seed
from swarmlab.contracts.models import HostTelemetry
from swarmlab.mcp import board_signer as bs
from swarmlab.mcp import join_cli
from swarmlab.mcp import submission_bundle_verifier as sbv
from swarmlab.telemetry import arena_board_verifier as reader
from witness_signing import WITNESS_KEY, seal, sign_receipt

ROOT = Path(__file__).resolve().parents[1]
PROBLEMS = ROOT / "problems"
SCRIPT = ROOT / "scripts" / "verify_arena_submission_bundle.py"
BOARD_KEY = keypair_from_seed(b"\x2a" * 32)
OTHER_KEY = keypair_from_seed(b"\x2b" * 32)
NOW = 1_798_200_000  # 2026-12-25
PATCH = "--- a/x\n+++ b/x\n@@ -1 +1 @@\n-SECRET-PATCH-OLD\n+SECRET-PATCH-NEW\n"
FAST = "fp2-proved-fast-cpu"
CPU = "cpu-perf-regression-v1"
OSS = "oss-ticket-pack-v1"
LEDGER = f"{CPU}:ledger"
PUBLIC = [(pack, name) for pack, problems in bs.PUBLIC_PACKS.items() for name in problems]
COLON_PACKS = tuple(
    pack for pack, problems in bs.PUBLIC_PACKS.items() if all(":" in name for name in problems)
)


def _real_held_out() -> list[tuple[str, str]]:
    """Held-out tasks of every colon pack, from its own files. New packs need no edit here."""
    found: list[tuple[str, str]] = []
    for pack in COLON_PACKS:
        manifest = PROBLEMS / pack / "manifest.json"
        if manifest.exists():
            tasks = cast("list[dict[str, Any]]", json.loads(manifest.read_text())["tasks"])
            names = [str(task["task_id"]) for task in tasks if task["split"] == "held_out"]
        else:
            assert pack == OSS, "this pack lists its held-out tasks somewhere else"
            names = list(oss_ticket_pack.HELD_OUT)
        assert names, pack
        found += [(pack, name) for name in names]
    return found


HELD_OUT = _real_held_out()


def _real_problems() -> dict[str, ProblemSpec]:
    specs = [
        *(build_fp2_problem(name) for name in FP2_PACKS),
        *(golf.build_yukon_commit_golf_problem(t.track_name) for t in golf.list_tracks()),
        *(prize.build_yukon_proximity_prize_problem(t.name) for t in prize.list_tracks()),
        build_yukon_consensus_fast_problem(),
        build_flashprove_cpu_verifier_problem(base_sha="0" * 40),
        *(build_dafny_problem_spec(t) for t in list_dafny_repair_tasks("train")),
        *(build_lean4_problem_spec(t) for t in list_lean4_proof_tasks("train")),
    ]
    return {spec.problem_id: spec for spec in specs}


REAL = _real_problems()


def _problem(problem_id: str) -> ProblemSpec:
    """The real specification, or a stand-in for the colon packs, which have none."""
    if problem_id in REAL:
        return REAL[problem_id]
    verifier = REAL[FAST].verifier.model_copy(update={"direction": MetricDirection.MAXIMIZE})
    return REAL[FAST].model_copy(update={"problem_id": problem_id, "verifier": verifier})


def _receipt(problem_id: str, *, patch: str = PATCH, **changes: Any) -> VerificationReceipt:
    options = {k: changes.pop(k) for k in ("key", "hostile") if k in changes}
    problem = changes.pop("problem", None) or _problem(problem_id)
    attempt = Attempt(
        attempt_id=sha256_text(f"{problem_id} {patch}"),
        problem_id=problem_id,
        base_sha=problem.base_sha,
        contributor_id="tester",
        model=ModelInfo(family="test", model_name="test"),
        hypothesis="h",
        patch_diff=patch,
        created_at=datetime(2026, 12, 24, tzinfo=UTC),
    )
    fields: dict[str, Any] = {
        "receipt_id": "0" * 64,
        "attempt_id": attempt.attempt_id,
        "problem_id": problem_id,
        "verdict": Verdict.PASS,
        "metric_value": 1.5,
        "metrics": {"score": 1.5},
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
    return sign_receipt(VerificationReceipt(**fields), problem, attempt, **options)


def _file_digests(pack: str) -> tuple[str, str]:
    """Pack and lock digests derived from the raw files, not from the signer."""
    lock = hashlib.sha256((PROBLEMS / pack / "lock.json").read_bytes()).hexdigest()
    manifest = PROBLEMS / pack / "manifest.json"
    return (
        hashlib.sha256(manifest.read_bytes()).hexdigest() if manifest.exists() else lock,
        lock,
    )


def _pin(problem_id: str) -> bs.ProblemPin:
    problem = _problem(problem_id)
    return bs.ProblemPin(
        problem_id=problem_id,
        direction=problem.verifier.direction,
        command_sha256=sha256_text(shlex.join(problem.verifier.command)),
        base_sha=problem.base_sha,
    )


def _trust(pack: str, problem_id: str, **changes: Any) -> sbv.Trust:
    known = bs.PUBLIC_PACKS.get(pack, {}).get(problem_id)
    options: dict[str, Any] = {
        "problems_dir": PROBLEMS,
        "as_of": NOW,
        "witness_public_keys": (WITNESS_KEY.public_key_hex,),
        "problem_pins": (_pin(problem_id),) if known and known.base_sha is None else (),
        **changes,
    }
    return sbv.Trust(**options)


@dataclass
class Bundle:
    """The files of one bundle, kept apart so that a test can change exactly one."""

    claims: dict[str, Any]
    receipt: Any
    patch: bytes
    board: Any = None

    def write(self, root: Path) -> Path:
        shutil.rmtree(root, ignore_errors=True)
        root.mkdir()
        files = {
            sbv.CLAIMS_FILE: json.dumps(self.claims).encode(),
            sbv.RECEIPT_FILE: json.dumps(self.receipt).encode(),
            sbv.PATCH_FILE: self.patch,
        }
        if self.board is not None:
            files[sbv.BOARD_FILE] = canonical_json_bytes(self.board)
        for name, data in files.items():
            _put(root / name, data)
        return root


def _put(path: Path, data: bytes) -> None:
    path.write_bytes(data)
    path.chmod(0o644)


def _entry(pack: str, receipt: VerificationReceipt, contributor: str) -> dict[str, Any]:
    pack_digest, lock = _file_digests(pack)
    known = bs.PUBLIC_PACKS[pack].get(receipt.problem_id)
    return {
        "track": "open_arena",
        "pack_id": pack,
        "pack_sha256": pack_digest,
        "lock_sha256": lock,
        "direction": known.direction.value if known else "maximize",
        "contributor": contributor,
        "receipt": receipt.model_dump(mode="json"),
    }


def _raw_board(entries: list[dict[str, Any]], *, when: int = NOW) -> dict[str, Any]:
    """A board signed by a holder of the real key who skips every admission rule."""
    entries = sorted(entries, key=lambda entry: entry["receipt"]["receipt_id"])
    body = {"version": "arena-snapshot-v1", "snapshot_time": when, "entries": entries}
    message = bs.SNAPSHOT_DOMAIN + b"\0" + canonical_json_bytes(body)
    return {**body, "signature_hex": BOARD_KEY.sign(message).hex()}


def _bundle(
    pack: str, problem_id: str, receipt: VerificationReceipt | None = None, *, board: bool = False
) -> Bundle:
    receipt = receipt or _receipt(problem_id)
    pack_digest, lock = _file_digests(pack) if pack in bs.PUBLIC_PACKS else ("0" * 64, "0" * 64)
    claims = {
        "schema_version": sbv.BUNDLE_SCHEMA,
        "pack_id": pack,
        "problem_id": problem_id,
        "contributor": "Player-1",
        "patch_sha256": receipt.patch_sha256,
        "pack_sha256": pack_digest,
        "lock_sha256": lock,
        "command_sha256": receipt.command_sha256,
        "base_sha": receipt.replayed_from_base_sha,
        "witness_public_key": receipt.signer_pubkey_hex,
    }
    raw_board = _raw_board([_entry(pack, receipt, "Player-1")]) if board else None
    return Bundle(claims, receipt.model_dump(mode="json"), PATCH.encode(), raw_board)


def _verify(bundle: Bundle, trust: sbv.Trust, tmp_path: Path) -> sbv.Report:
    return sbv.verify_bundle(bundle.write(tmp_path / "bundle"), trust)


def _reader_accepts(pack: str, receipt: VerificationReceipt, floor: EvidenceLevel) -> bool:
    """Ask the telemetry verifier, pinned to every public problem of the pack."""
    pack_digest, lock = _file_digests(pack)
    pins = [
        reader.Pin(
            pack_id=pack,
            problem_id=name,
            pack_sha256=pack_digest,
            lock_sha256=lock,
            direction=problem.direction,
        )
        for name, problem in bs.PUBLIC_PACKS[pack].items()
    ]
    try:
        reader.verify_board(
            canonical_json_bytes(_raw_board([_entry(pack, receipt, "Player-1")])),
            trusted_keys=[BOARD_KEY.public_key, WITNESS_KEY.public_key],
            pins=pins,
            evidence_floor=floor,
            maximum_time=NOW,
        )
    except reader.Refused:
        return False
    return True


def _signer_accepts(pack: str, receipt: VerificationReceipt, trust: sbv.Trust) -> bool:
    try:
        bs.sign_snapshot(
            [bs.ArenaRow(receipt, "Player-1")],
            pins=bs.load_pack_pins(PROBLEMS / pack),
            key=BOARD_KEY,
            trusted_witness_pubkeys=trust.witness_public_keys,
            snapshot_time=NOW,
            problem_pins=trust.problem_pins,
        )
    except bs.BoardSignerError:
        return False
    return True


# --- all packs, and agreement with the signer and the reader ----------------


def test_the_catalogue_is_complete() -> None:
    # Synthetic fixtures, not public arena packs.
    unpublished = {"asr-turn-taking-pack-v1", "turn-endpoint-v1"}
    inventory = {path.name for path in PROBLEMS.iterdir()}
    assert unpublished <= inventory
    assert {pack for pack, _ in PUBLIC} == inventory - unpublished
    assert {CPU, OSS} < set(COLON_PACKS)
    assert len(HELD_OUT) == len(set(HELD_OUT))
    listed = {
        (pack, name) for pack in COLON_PACKS for name in join_cli.KNOWN_REPO_HELD_OUT_BY_PACK[pack]
    }
    assert set(HELD_OUT) == listed


@pytest.mark.parametrize("pack", sorted(bs.PUBLIC_PACKS))
def test_every_public_problem_is_admitted_like_the_signer_and_reader(
    pack: str, tmp_path: Path
) -> None:
    for name in bs.PUBLIC_PACKS[pack]:
        receipt = _receipt(name)
        trust = _trust(pack, name)
        report = _verify(_bundle(pack, name, receipt), trust, tmp_path)
        assert report.verdict == "ADMITTED", (name, report.checks)
        assert report.checks["board.entry"].status == "NOT_SUPPLIED"
        assert _signer_accepts(pack, receipt, trust), name
        assert _reader_accepts(pack, receipt, EvidenceLevel.VERIFIED_ORACLE), name
        assert not join_cli._is_known_repo_held_out(name, pack_id=pack), name
        with_board = _bundle(pack, name, receipt, board=True)
        trust = replace(trust, board_public_key=BOARD_KEY.public_key_hex)
        report = _verify(with_board, trust, tmp_path)
        assert (report.verdict, report.checks["board.entry"].status) == ("ADMITTED", "PASS"), name


def _spellings(name: str) -> Iterator[str]:
    wide = "".join(chr(ord(c) + 0xFEE0) if "!" <= c <= "~" else c for c in name)
    yield from (
        name.upper(),
        name.title(),
        wide,
        f" {name}",
        f"{name} ",
        f"{name}\n",
        f"{name}\t",
        f"\u00a0{name}",
        f"{name}\u200b",
        name.replace("_", "-"),
        name.replace("-", "_"),
        name.replace("e", "\u0435"),  # Cyrillic
        name.replace(":", "/"),
        name.replace(":", "::"),
        name.replace(":", "\uff1a"),
        f"x:{name}",
        f"{name}:x",
        f"./{name}",
        f"{name}\x00",
    )


def _generated_ids() -> list[tuple[str, str]]:
    seen: dict[tuple[str, str], None] = {}
    tails = {name.rpartition(":")[2]: None for pack, name in PUBLIC if pack in COLON_PACKS}
    tails.update({name: None for _, name in HELD_OUT})
    for pack in COLON_PACKS:
        for tail in tails:  # Every known task name under every colon pack, and bare.
            seen[pack, f"{pack}:{tail}"] = None
            seen[pack, tail] = None
    for pack, name in HELD_OUT:
        for form in (name, f"{pack}:{name}"):
            seen.update({(pack, spelling): None for spelling in _spellings(form)})
    for pack, problems in bs.PUBLIC_PACKS.items():
        name = LEDGER if pack == CPU else next(iter(problems))
        seen.update({(pack, spelling): None for spelling in _spellings(name)})
        for other, other_problems in bs.PUBLIC_PACKS.items():
            if other != pack:
                seen[pack, next(iter(other_problems))] = None
        for held_out in join_cli.KNOWN_REPO_HELD_OUT_BY_PACK.get(pack, ()):
            seen[pack, held_out] = None
    return list(seen)


@pytest.mark.slow
def test_generated_ids_agree_with_the_signer_reader_and_join_cli(tmp_path: Path) -> None:
    ids = _generated_ids()
    admitted: set[str] = set()
    held_out = 0
    for pack, name in ids:
        receipt = _receipt(name)
        trust = _trust(pack, name)
        report = _verify(_bundle(pack, name, receipt), trust, tmp_path)
        ok = report.verdict == "ADMITTED"
        assert ok or report.verdict == "REFUSED", (pack, name)
        assert ok is _signer_accepts(pack, receipt, trust), (pack, name)
        assert ok is _reader_accepts(pack, receipt, EvidenceLevel.VERIFIED_ORACLE), (pack, name)
        if join_cli._is_known_repo_held_out(name, pack_id=pack):
            held_out += 1
            assert not ok, (pack, name)
        if ok:
            admitted.add(name)
        else:
            assert "problem_id" not in report.facts
            assert json.dumps(name)[1:-1] not in sbv.render_json(report) or len(name) < 12
    assert LEDGER in admitted and f"{OSS}:ledger" not in admitted
    assert admitted < {name for _, name in PUBLIC}
    assert {(pack, f"{pack}:{name}") for pack, name in HELD_OUT} < set(ids)
    assert held_out > 10 * len(HELD_OUT)


@pytest.mark.parametrize(
    ("pack", "name", "detail"),
    [
        (OSS, f"{OSS}:ledger", "held-out"),
        (OSS, "ledger", "held-out"),
        (CPU, "ledger", "held-out"),
        (CPU, f"{OSS}:ledger", "not a public problem"),
        (OSS, LEDGER, "not a public problem"),
        ("no-such-pack", LEDGER, "not a public pack"),
        ("../problems/" + CPU, LEDGER, "not a public pack"),
    ],
)
def test_ledger_is_scoped_by_pack(pack: str, name: str, detail: str, tmp_path: Path) -> None:
    report = _verify(_bundle(pack, name), _trust(pack, name), tmp_path)
    assert report.verdict == "REFUSED"
    assert detail in report.checks["problem.public"].detail


@pytest.mark.parametrize(
    "changes",
    [
        {},
        {"metric_value": -3.0},
        {"metrics": {"heldout_used": 0.0, "heldout_pool_size": 0.0}},
        {"metrics": {"heldout_used": 1.0, "heldout_pool_size": 2.0}},
        {"metrics": {"held_out_score": 1.0}},
        {"metrics": {"free text": 1.0}},
        {"key": OTHER_KEY},
        {"hostile": ()},
        {"hostile": (), "evidence_level": EvidenceLevel.LIMITED},
        {"evidence_level": EvidenceLevel.LIMITED},
        {"evidence_level": EvidenceLevel.UNTESTED},
        {"security_acceptance": False, "evidence_level": EvidenceLevel.LIMITED},
        {
            "sandbox_kind": SandboxKind.BWRAP,
            "security_acceptance": False,
            "evidence_level": EvidenceLevel.LIMITED,
        },
        {"allow_unsandboxed_reason": "dev"},
        {"verdict": Verdict.FAIL, "evidence_level": EvidenceLevel.UNTESTED},
        {"failure_reason": "odd"},
        {"environment_digest": "free text with spaces"},
        {"replayed_from_base_sha": "a" * 40},
        {"verified_at": datetime(2026, 12, 26, tzinfo=UTC)},
        {"problem": REAL["yukon-commit-golf"]},
    ],
    ids=lambda c: "-".join(c) or "clean",
)
@pytest.mark.parametrize("floor", [EvidenceLevel.VERIFIED_ORACLE, EvidenceLevel.LIMITED])
def test_receipt_rules_agree_with_the_signer_and_reader(
    changes: dict[str, Any], floor: EvidenceLevel, tmp_path: Path
) -> None:
    receipt = _receipt(FAST, **changes)
    trust = _trust(FAST, FAST, min_evidence_level=floor)
    report = _verify(_bundle(FAST, FAST, receipt), trust, tmp_path)
    signed = _signer_accepts(FAST, receipt, trust) and receipt.evidence_level >= floor
    assert report.verdict == ("ADMITTED" if signed else "REFUSED"), report.checks
    # The reader has no command or base pin, so it may accept more, never less.
    assert not signed or _reader_accepts(FAST, receipt, floor)


# --- trusted values ---------------------------------------------------------


def test_missing_trust_is_incomplete_even_when_the_bundle_offers_it(tmp_path: Path) -> None:
    bundle = _bundle(CPU, LEDGER, board=True)
    full = _trust(CPU, LEDGER, board_public_key=BOARD_KEY.public_key_hex)
    assert _verify(bundle, full, tmp_path).verdict == "ADMITTED"
    for missing, check in (
        ({"witness_public_keys": ()}, "receipt.signer_key"),
        ({"problem_pins": ()}, "pins.problem"),
        ({"board_public_key": None}, "board.entry"),
    ):
        report = _verify(bundle, replace(full, **missing), tmp_path)
        assert (report.verdict, report.checks[check].status) == ("INCOMPLETE", "MISSING"), missing
    report = _verify(bundle, _trust(CPU, LEDGER, witness_public_keys=(), problem_pins=()), tmp_path)
    assert report.verdict == "INCOMPLETE"
    for check in ("receipt.signer_key", "receipt.signature", "receipt.admission"):
        assert report.checks[check].status == "MISSING"
    assert report.trusted["witness_public_keys"] == {"source": "none", "values": []}
    assert report.trusted["problem_pins"] == []


def test_a_bad_bundle_is_refused_even_without_trusted_values(tmp_path: Path) -> None:
    bundle = _bundle(CPU, LEDGER)
    bundle.receipt["metric_value"] = 9.0
    trust = _trust(CPU, LEDGER, witness_public_keys=(), problem_pins=())
    report = _verify(bundle, trust, tmp_path)
    assert report.verdict == "REFUSED"
    assert report.checks["receipt.signature"].status == "FAIL"


@pytest.mark.parametrize(
    "changes",
    [
        {"witness_public_keys": (OTHER_KEY.public_key_hex,)},
        {"problem_pins": (_pin(LEDGER).model_copy(update={"command_sha256": "0" * 64}),)},
        {"problem_pins": (_pin(LEDGER).model_copy(update={"base_sha": "0" * 40}),)},
        {"problem_pins": (_pin(f"{CPU}:postings"),)},
        {"problem_pins": (_pin(LEDGER), _pin(f"{CPU}:postings"))},
        {"board_public_key": OTHER_KEY.public_key_hex},
        {"as_of": NOW - 1},
        {"as_of": 0},
    ],
    ids=lambda c: "-".join(c),
)
def test_every_trusted_value_decides(changes: dict[str, Any], tmp_path: Path) -> None:
    trust = _trust(CPU, LEDGER, board_public_key=BOARD_KEY.public_key_hex)
    bundle = _bundle(CPU, LEDGER, board=True)
    assert _verify(bundle, trust, tmp_path).verdict == "ADMITTED"
    assert _verify(bundle, replace(trust, **changes), tmp_path).verdict == "REFUSED"


def test_registry_pin_wins_over_an_argument(tmp_path: Path) -> None:
    bundle = _bundle(FAST, FAST)
    report = _verify(bundle, _trust(FAST, FAST, problem_pins=(_pin(FAST),)), tmp_path)
    assert report.verdict == "ADMITTED"
    rows = cast("list[dict[str, str]]", report.trusted["problem_pins"])
    assert [(row["source"], row["status"]) for row in rows] == [
        ("argument", "matched"),
        ("registry", "matched"),
    ]
    wrong = _pin(FAST).model_copy(update={"base_sha": "a" * 40})
    report = _verify(bundle, _trust(FAST, FAST, problem_pins=(wrong,)), tmp_path)
    assert report.verdict == "REFUSED"


def test_pack_pins_come_from_the_checkout(tmp_path: Path) -> None:
    problems = tmp_path / "problems"
    shutil.copytree(PROBLEMS / FAST, problems / FAST)
    trust = _trust(FAST, FAST, problems_dir=problems)
    assert _verify(_bundle(FAST, FAST), trust, tmp_path).verdict == "ADMITTED"
    lock = problems / FAST / "lock.json"
    _put(lock, lock.read_bytes() + b"\n")
    report = _verify(_bundle(FAST, FAST), trust, tmp_path)
    assert (report.verdict, report.checks["pins.pack"].status) == ("REFUSED", "FAIL")
    lock.unlink()
    with pytest.raises(sbv.BundleInputError, match="checkout"):
        _verify(_bundle(FAST, FAST), trust, tmp_path)
    root = _bundle(FAST, FAST).write(tmp_path / "bundle")
    with pytest.raises(sbv.BundleInputError, match="inside the bundle"):
        sbv.verify_bundle(root, _trust(FAST, FAST, problems_dir=root / "problems"))


@pytest.mark.parametrize(
    "changes",
    [
        {"as_of": -1},
        {"as_of": True},
        {"as_of": 10**15},
        {"witness_public_keys": ("zz",)},
        {"witness_public_keys": (WITNESS_KEY.public_key_hex.upper() + "\n",)},
        {"board_public_key": ""},
        {"min_evidence_level": 4},
    ],
    ids=str,
)
def test_unusable_trust_is_an_input_error(changes: dict[str, Any]) -> None:
    with pytest.raises(sbv.BundleInputError):
        _trust(FAST, FAST, **changes)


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


def _edit(record: Any, path: tuple[str | int, ...]) -> Any:
    edited = copy.deepcopy(record)
    parent = edited
    for part in path[:-1]:
        parent = parent[part]
    parent[path[-1]] = _changed(parent[path[-1]])
    return edited


# Without a board, nothing vouches for these. The report says so.
UNPROTECTED = {("receipt", "verified_at"), ("receipt", "duration_seconds")} | {
    ("claims", "contributor")
}


@pytest.mark.parametrize("board", [True, False])
def test_changing_any_one_value_refuses_the_bundle(board: bool, tmp_path: Path) -> None:
    trust = _trust(CPU, LEDGER, board_public_key=BOARD_KEY.public_key_hex if board else None)
    bundle = _bundle(CPU, LEDGER, board=board)
    assert _verify(bundle, trust, tmp_path).verdict == "ADMITTED"
    count = 0
    for part in ("claims", "receipt", *(["board"] if board else [])):
        original = getattr(bundle, part)
        for path in _leaves(original):
            edited = replace(bundle, **{part: _edit(original, path)})
            verdict = _verify(edited, trust, tmp_path).verdict
            if not board and (part, path[0]) in UNPROTECTED:
                assert verdict == "ADMITTED", (part, path)
            else:
                assert verdict == "REFUSED", (part, path)
            count += 1
    assert count > (70 if board else 35)
    for patch in (
        PATCH.encode()[:-1],
        PATCH.encode() + b"\n",
        PATCH.replace("\n", "\r\n").encode(),
    ):
        assert _verify(replace(bundle, patch=patch), trust, tmp_path).verdict == "REFUSED"


def test_consistent_lies_about_the_patch_or_problem_are_refused(tmp_path: Path) -> None:
    """The submitter controls the patch and the claims together, but not the receipt."""
    swapped = PATCH.replace("NEW", "EVIL").encode()
    bundle = replace(_bundle(FAST, FAST), patch=swapped)
    bundle.claims["patch_sha256"] = hashlib.sha256(swapped).hexdigest()
    report = _verify(bundle, _trust(FAST, FAST), tmp_path)
    assert (report.verdict, report.checks["patch.digest"].status) == ("REFUSED", "FAIL")
    # Both problems are public and pinned in the registry, so only the comparison can tell.
    pack = "yukon-commit-golf"
    claimed, actual = list(bs.PUBLIC_PACKS[pack])[:2]
    bundle = _bundle(pack, actual)
    pin = _pin(claimed)
    bundle.claims.update(
        problem_id=claimed, command_sha256=pin.command_sha256, base_sha=pin.base_sha
    )
    report = _verify(bundle, _trust(pack, claimed), tmp_path)
    assert (report.verdict, report.checks["problem.public"].status) == ("REFUSED", "FAIL")


@pytest.mark.parametrize("board", [True, False])
def test_a_number_that_changes_when_parsed_is_refused(board: bool, tmp_path: Path) -> None:
    """The signature covers the parsed float, so the file must not show another number."""
    trust = _trust(CPU, LEDGER, board_public_key=BOARD_KEY.public_key_hex if board else None)
    places: list[tuple[str | int, ...]] = [
        ("metric_value",),
        ("metrics", "score"),
        ("timing_samples_s", 1),
        ("warmup_samples_s", 0),
    ]
    for value in (2**53, 2**60, 10**20):
        number = float(value)
        receipt = _receipt(
            LEDGER,
            metric_value=number,
            metrics={"score": number},
            timing_samples_s=[1.0, number],
            warmup_samples_s=[number],
        )
        bundle = _bundle(CPU, LEDGER, receipt, board=board)
        for place in places:
            root = bundle.write(tmp_path / "bundle")
            raw = copy.deepcopy(bundle.receipt)
            parent = raw
            for part in place[:-1]:
                parent = parent[part]
            cases = {
                str(value): "",
                f"{value}.0": "",
                repr(number): "",
                str(value + 1): "receipt.format",
                f"{value + 1}.0": "receipt.format",
                f"{value}.0000001": "receipt.format",
                str(2**53 - 1): "receipt.signature",  # Exact, so only the signature can tell.
            }
            for token, failing in cases.items():
                parent[place[-1]] = "TOKEN"
                _put(root / sbv.RECEIPT_FILE, json.dumps(raw).replace('"TOKEN"', token).encode())
                report = sbv.verify_bundle(root, trust)
                if failing:
                    assert report.verdict == "REFUSED", (place, token)
                    assert report.checks[failing].status == "FAIL", (place, token)
                else:
                    assert report.verdict == "ADMITTED", (place, token, report.checks)


def _texts(value: Any, token: str) -> dict[str, bool]:
    """Other JSON texts for one value, each with whether it still states the same value."""
    if isinstance(value, bool) or value is None:
        return {"0": False, "1": False, '""': False}
    if isinstance(value, int | float):
        whole = float(value).is_integer()
        digits = token if "." in token else f"{token}.0"
        return {
            f"{digits}00000000000000000001": False,
            f"{digits}{'0' * 400}1": False,
            f"0e{'9' * 30}": False,
            f'"{token}"': False,
            f"{digits}0": True,
            f"{digits}E+0": True,
            str(int(value)) if whole else token: True,
        }
    assert isinstance(value, str)
    escaped = f"\\u{ord(value[0]):04x}{value[1:]}"
    changed = (f" {value}", f"{value} ", f"{value}\n", f"{value}\u200b", f"{value}\0")
    respelled = (value.upper(), value.title(), value.lower(), "\uff10" + value[1:])
    return {
        **{json.dumps(text): text == value for text in (*changed, *respelled)},
        f'"{escaped}"': True,
    }


@pytest.mark.slow
@pytest.mark.parametrize("part", ["claims", "receipt", "board"])
def test_every_written_value_is_the_one_that_was_checked(part: str, tmp_path: Path) -> None:
    """Rewrite each value of each file as text. Another value must never be admitted."""
    pack = "yukon-commit-golf"
    first, second = list(bs.PUBLIC_PACKS[pack])[:2]
    samples: dict[str, Any] = {"timing_samples_s": [0.1, 2.0], "warmup_samples_s": [0.3]}
    mine = _receipt(first, metadata={"messages_sha256": "a" * 64}, **samples)
    telemetry = HostTelemetry(ipc=1.5, cycles=10, anomalies=("noisy",))
    bundle = _bundle(pack, first, mine)
    bundle.board = _raw_board(
        [_entry(pack, mine, "Player-1"), _entry(pack, _receipt(second, **samples), "Player-2")]
    )
    bundle.receipt["host_telemetry"] = telemetry.model_dump(mode="json")
    trust = _trust(pack, first, board_public_key=BOARD_KEY.public_key_hex)
    root = bundle.write(tmp_path / "bundle")
    assert sbv.verify_bundle(root, trust).verdict == "ADMITTED"
    path = (
        root
        / {
            "claims": sbv.CLAIMS_FILE,
            "receipt": sbv.RECEIPT_FILE,
            "board": sbv.BOARD_FILE,
        }[part]
    )
    original = getattr(bundle, part)
    numbers = same = 0
    for place in _leaves(original):
        edited = copy.deepcopy(original)
        parent = edited
        for step in place[:-1]:
            parent = parent[step]
        value = parent[place[-1]]
        if value in ([], {}):
            continue
        numbers += isinstance(value, int | float) and not isinstance(value, bool)
        parent[place[-1]] = "TOKEN"
        frame = json.dumps(edited)
        for text, keeps in _texts(value, json.dumps(value)).items():
            _put(path, frame.replace('"TOKEN"', text).encode())
            verdict = sbv.verify_bundle(root, trust).verdict
            if verdict == "ADMITTED":
                # verified_at is read as a time. Telemetry is unsigned and never published, so
                # another text there is another claim, but its numbers must keep their value.
                free = part == "receipt" and (
                    place == ("verified_at",)
                    or (place[0] == "host_telemetry" and (value is None or isinstance(value, str)))
                )
                assert keeps or free, (place, text)
                same += 1
            else:
                assert verdict == "REFUSED", (place, text)
                # Integer fields and the board's normal form also refuse some equal numbers.
                assert not keeps or not isinstance(value, str), (place, text)
    assert same >= len(list(_leaves(original))) // 2
    # Per receipt: level, metric, one named metric, duration, two samples and one warmup. Then
    # four numbers in the telemetry, and the time of the board.
    assert numbers == {"claims": 0, "receipt": 7 + 4, "board": 2 * 7 + 1}[part]


def test_the_value_comparison_does_not_rely_on_the_models() -> None:
    """Today the strict models refuse these first. The comparison must hold without them."""
    same: list[tuple[object, object]] = [
        ("a", "a"),
        (None, None),
        (True, True),
        (1, 1.0),
        (Decimal("0.10"), 0.1),
        ({"a": [1, {"b": "c"}]}, {"a": [1, {"b": "c"}], "default": None}),
    ]
    different: list[tuple[object, object]] = [
        ("a", "b"),
        ("1", 1),
        (1, "1"),
        (None, ""),
        (True, 1),
        (1, True),
        (Decimal("1.0"), True),
        (False, 0),
        (2**53 + 1, float(2**53)),
        (Decimal("0.10000000000000000001"), 0.1),
        ([1], [1, 2]),
        ([1], 1),
        ({"a": 1}, {}),
        ({"a": 1}, [1]),
    ]
    assert all(sbv._keeps_values(raw, parsed) for raw, parsed in same)
    for raw, parsed in different:
        assert not sbv._keeps_values(raw, parsed), (raw, parsed)
        assert not sbv._keeps_values({"x": [raw]}, {"x": [parsed]}), (raw, parsed)


def test_equal_shapes_are_harmless_in_the_receipt_only(tmp_path: Path) -> None:
    trust = _trust(FAST, FAST, board_public_key=BOARD_KEY.public_key_hex)
    bundle = _bundle(FAST, FAST, _receipt(FAST, metric_value=0.0), board=True)
    null = '"failure_reason": null, '
    for name, part in ((sbv.RECEIPT_FILE, "receipt"), (sbv.BOARD_FILE, "board")):
        text = json.dumps(getattr(bundle, part))
        for old, new, allowed in (
            ('"metric_value": 0.0', '"metric_value": -0.0', part == "receipt"),
            (null, "", part == "receipt"),
            (null, null * 2, False),
            ('"metric_value"', '"metric_\\u0076alue"', True),
        ):
            assert old in text
            root = bundle.write(tmp_path / "bundle")
            _put(root / name, text.replace(old, new, 1).encode())
            verdict = sbv.verify_bundle(root, trust).verdict
            assert verdict == ("ADMITTED" if allowed else "REFUSED"), (part, new)


def test_only_the_receipts_timestamp_may_be_spelled_differently(tmp_path: Path) -> None:
    trust = _trust(FAST, FAST, board_public_key=BOARD_KEY.public_key_hex)
    bundle = _bundle(FAST, FAST, board=True)
    assert bundle.receipt["verified_at"] == "2026-12-24T00:00:00Z"
    for text, verdict in (
        ("2026-12-24T00:00:00+00:00", "ADMITTED"),
        ("2026-12-24T01:00:00+01:00", "ADMITTED"),
        ("2026-12-24T00:00:00.0000009Z", "ADMITTED"),
        ("2026-12-24T00:00:00.000001Z", "REFUSED"),
        ("2026-12-24T00:00:00", "REFUSED"),
    ):
        receipt = {**bundle.receipt, "verified_at": text}
        assert _verify(replace(bundle, receipt=receipt), trust, tmp_path).verdict == verdict, text
        board = copy.deepcopy(bundle.board)
        board["entries"][0]["receipt"]["verified_at"] = text
        report = _verify(replace(bundle, board=board), trust, tmp_path)
        assert report.checks["board.entry"].status == "FAIL", text
        # A board key holder may sign another offset for the same instant, but no other form.
        signed = _raw_board(board["entries"])
        report = _verify(replace(bundle, board=signed), trust, tmp_path)
        assert (report.verdict == "ADMITTED") is text.endswith("+01:00"), text


def test_receipts_as_our_writers_print_them_keep_their_numbers(tmp_path: Path) -> None:
    numbers = [0.1, 1 / 3, 5e-324, 1.7976931348623157e308, 123456789.123456789, 1e22, 1e-7]
    for number in numbers:
        receipt = _receipt(
            FAST,
            metric_value=number,
            metrics={"score": number, "other": -number},
            timing_samples_s=[number],
            host_telemetry=HostTelemetry(),
        )
        root = _bundle(FAST, FAST, receipt).write(tmp_path / "bundle")
        for text in (
            receipt.model_dump_json(),
            json.dumps(receipt.model_dump(mode="json")),
            canonical_json_bytes(receipt.model_dump(mode="json")).decode(),
        ):
            _put(root / sbv.RECEIPT_FILE, text.encode())
            assert sbv.verify_bundle(root, _trust(FAST, FAST)).verdict == "ADMITTED", number
    root = _bundle(FAST, FAST).write(tmp_path / "bundle")
    text = (root / sbv.RECEIPT_FILE).read_text()
    huge = text.replace('"duration_seconds": 1.0', '"duration_seconds": 0e' + "9" * 30)
    assert huge != text
    _put(root / sbv.RECEIPT_FILE, huge.encode())
    assert sbv.verify_bundle(root, _trust(FAST, FAST)).verdict == "REFUSED"


def test_missing_files_are_incomplete(tmp_path: Path) -> None:
    trust = _trust(FAST, FAST, board_public_key=BOARD_KEY.public_key_hex)
    for name in sbv.MAX_FILE_BYTES:
        root = _bundle(FAST, FAST, board=True).write(tmp_path / "bundle")
        (root / name).unlink()
        assert sbv.verify_bundle(root, trust).verdict == "INCOMPLETE", name


def test_attacker_who_fixes_every_digest_still_needs_the_witness_key(tmp_path: Path) -> None:
    trust = _trust(FAST, FAST)
    good = _receipt(FAST)
    unsigned = seal(good.model_copy(update={"signature_hex": None, "signer_pubkey_hex": None}))
    limited = _receipt(FAST, hostile=(), evidence_level=EvidenceLevel.LIMITED)
    raised = seal(limited.model_copy(update={"evidence_level": EvidenceLevel.VERIFIED_ORACLE}))
    better = seal(good.model_copy(update={"metric_value": 0.1}))
    no_proof = seal(good.model_copy(update={"hostile_attestations": None}))
    order = 2**252 + 27742317777372353535851937790883648493
    signature = bytes.fromhex(good.signature_hex or "")
    scalar = int.from_bytes(signature[32:], "little") + order
    malleable = signature[:32] + scalar.to_bytes(32, "little")
    twisted = seal(good.model_copy(update={"signature_hex": malleable.hex()}))
    for bad in (unsigned, raised, better, no_proof, twisted, _receipt(FAST, key=OTHER_KEY)):
        report = _verify(_bundle(FAST, FAST, bad), trust, tmp_path)
        assert report.verdict == "REFUSED"
    # A relabelled replay is still signed: attempt_id is one of the reported unsigned fields.
    relabelled = seal(good.model_copy(update={"attempt_id": "c" * 64}))
    assert _verify(_bundle(FAST, FAST, relabelled), trust, tmp_path).verdict == "ADMITTED"


def test_the_receipts_own_key_must_be_the_trusted_one(tmp_path: Path) -> None:
    """A receipt that is valid under its own key proves nothing."""
    report = _verify(
        _bundle(FAST, FAST, _receipt(FAST, key=OTHER_KEY)), _trust(FAST, FAST), tmp_path
    )
    assert report.checks["receipt.signer_key"].status == "FAIL"
    assert report.checks["receipt.signature"].status == "FAIL"
    # Naming a trusted key is not a signature by it, and neither rendering may say so.
    forged = seal(_receipt(FAST).model_copy(update={"signature_hex": "0" * 128}))
    report = _verify(_bundle(FAST, FAST, forged), _trust(FAST, FAST), tmp_path)
    assert report.verdict == "REFUSED"
    assert report.checks["receipt.signer_key"] == sbv.Check(
        "PASS", "the receipt names a trusted Witness public key"
    )
    assert report.checks["receipt.signature"].status == "FAIL"
    for text in (sbv.render_json(report), sbv.render_markdown(report)):
        assert "names a trusted Witness public key" in text
        assert "was signed with" not in text
    passed = [check.detail for check in report.checks.values() if check.status == "PASS"]
    assert not any("signature" in detail or "signed with" in detail for detail in passed)
    bundle = _bundle(FAST, FAST)
    bundle.claims["witness_public_key"] = OTHER_KEY.public_key_hex
    assert _verify(bundle, _trust(FAST, FAST), tmp_path).verdict == "REFUSED"
    del bundle.claims["witness_public_key"]
    assert _verify(bundle, _trust(FAST, FAST), tmp_path).verdict == "ADMITTED"


# --- evidence ---------------------------------------------------------------


def test_the_evidence_level_is_reported_as_unsigned(tmp_path: Path) -> None:
    report = _verify(_bundle(FAST, FAST), _trust(FAST, FAST), tmp_path)
    assert report.facts["evidence_level_unsigned"] == "verified_oracle"
    assert report.facts["signed_support"] == "verified_oracle"
    limited = _receipt(FAST, hostile=(), evidence_level=EvidenceLevel.LIMITED)
    trust = _trust(FAST, FAST, min_evidence_level=EvidenceLevel.LIMITED)
    lower = _verify(_bundle(FAST, FAST, limited), trust, tmp_path)
    assert (lower.verdict, lower.facts["signed_support"]) == ("ADMITTED", "limited")
    floor = cast("dict[str, object]", lower.trusted["min_evidence_level"])
    assert (floor["value"], floor["below_default"]) == ("limited", True)
    for text in (sbv.render_json(report), sbv.render_markdown(report)):
        assert "does not cover evidence_level" in text
        assert "this field is not signed" in text
        for name in join_cli.WITNESS_UNSIGNED_RECEIPT_FIELDS:
            assert name in text


# --- board ------------------------------------------------------------------


def test_board_must_list_exactly_this_submission(tmp_path: Path) -> None:
    trust = _trust(CPU, LEDGER, board_public_key=BOARD_KEY.public_key_hex)
    mine = _receipt(LEDGER)
    other = _receipt(LEDGER, patch=PATCH + "+x\n")
    neighbour = _receipt(f"{CPU}:postings")
    bundle = _bundle(CPU, LEDGER, mine)
    own = _entry(CPU, mine, "Player-1")
    telemetry = HostTelemetry(anomalies=("noisy",))
    cases: list[tuple[dict[str, Any], str]] = [
        (_raw_board([own, _entry(CPU, other, "Player-2")]), "ADMITTED"),
        (_raw_board([own], when=NOW - 60), "ADMITTED"),
        (_raw_board([own], when=NOW + 1), "REFUSED"),
        (_raw_board([_entry(CPU, other, "Player-1")]), "REFUSED"),
        (_raw_board([_entry(CPU, mine, "Player-2")]), "REFUSED"),
        (_raw_board([own, _entry(CPU, neighbour, "Player-2")]), "REFUSED"),
    ]
    for board, verdict in cases:
        report = _verify(replace(bundle, board=board), trust, tmp_path)
        assert report.verdict == verdict, report.checks["board.entry"]
    old_pack = _raw_board([{**own, "lock_sha256": "0" * 64}])
    report = _verify(replace(bundle, board=old_pack), trust, tmp_path)
    assert (report.verdict, report.checks["board.entry"].detail) == (
        "REFUSED",
        "snapshot was made for another pack version",
    )
    aged = _verify(replace(bundle, board=cases[1][0]), trust, tmp_path)
    assert aged.facts["board_snapshot_time"] == NOW - 60
    assert aged.facts["board_age_seconds"] == 60
    pinned = replace(trust, board_problem_pins=(_pin(f"{CPU}:postings"),))
    assert _verify(replace(bundle, board=cases[5][0]), pinned, tmp_path).verdict == "ADMITTED"
    wrong = _pin(f"{CPU}:postings").model_copy(update={"command_sha256": "0" * 64})
    changed = replace(trust, board_problem_pins=(wrong,))
    assert _verify(replace(bundle, board=cases[5][0]), changed, tmp_path).verdict == "REFUSED"
    # Telemetry never reaches a board, so it must not break the comparison.
    noisy = _bundle(CPU, LEDGER, mine.model_copy(update={"host_telemetry": telemetry}))
    assert _verify(replace(noisy, board=cases[0][0]), trust, tmp_path).verdict == "ADMITTED"


def test_every_pin_used_for_the_board_is_reported(tmp_path: Path) -> None:
    def pins(report: sbv.Report) -> list[dict[str, str]]:
        for text in (sbv.render_json(report), sbv.render_markdown(report)):
            assert "Canary" not in text
        payload = json.loads(sbv.render_json(report))
        return payload["trusted"]["board_problem_pins"]

    def row(
        name: str, source: str, pin: bs.ProblemPin | None = None, status: str = "matched"
    ) -> dict[str, str]:
        pin = pin or _pin(name)
        return {
            "status": status,
            "problem_id": name,
            "source": source,
            "command_sha256": pin.command_sha256,
            "base_sha": pin.base_sha,
        }

    others = [f"{CPU}:scheduler", f"{CPU}:postings"]
    mine = _receipt(LEDGER)
    bundle = _bundle(CPU, LEDGER, mine)
    bundle.board = _raw_board(
        [
            _entry(CPU, mine, "Player-1"),
            *(_entry(CPU, _receipt(name), f"Other-{i}") for i, name in enumerate(others)),
        ]
    )
    key = BOARD_KEY.public_key_hex
    good = tuple(_pin(name) for name in others)
    trust = _trust(CPU, LEDGER, board_public_key=key, board_problem_pins=good)
    report = _verify(bundle, trust, tmp_path)
    assert report.verdict == "ADMITTED"
    assert pins(report) == [row(name, "argument") for name in sorted(others)]
    assert f"{CPU}:postings" in sbv.render_markdown(report)
    # A pin that causes a refusal is reported too. An ID that is not public is never echoed.
    wrong = good[0].model_copy(update={"base_sha": "a" * 40})
    report = _verify(bundle, replace(trust, board_problem_pins=(wrong, good[1])), tmp_path)
    assert report.verdict == "REFUSED"
    assert pins(report) == [
        row(others[1], "argument", None, "unconfirmed"),
        row(others[0], "argument", wrong, "unconfirmed"),
    ]
    odd = good[0].model_copy(update={"problem_id": "Canary"})
    report = _verify(bundle, replace(trust, board_problem_pins=(*good, odd)), tmp_path)
    assert (report.verdict, len(pins(report))) == ("REFUSED", 2)

    # Problems whose pins are fixed in the registry need no argument, and are reported as well.
    first, second = list(bs.PUBLIC_PACKS["yukon-commit-golf"])[:2]
    mine = _receipt(first)
    bundle = _bundle("yukon-commit-golf", first, mine)
    entries = [_entry("yukon-commit-golf", mine, "Player-1")]
    entries.append(_entry("yukon-commit-golf", _receipt(second), "Player-2"))
    bundle.board = _raw_board(entries)
    trust = _trust("yukon-commit-golf", first, board_public_key=key)
    report = _verify(bundle, trust, tmp_path)
    assert (report.verdict, pins(report)) == ("ADMITTED", [row(second, "registry")])
    # Also when that pin is what refuses the board. The values come from the registry only.
    liar = seal(_receipt(second).model_copy(update={"command_sha256": "0" * 64}))
    entries[1] = _entry("yukon-commit-golf", liar, "Player-2")
    bundle.board = _raw_board(entries)
    report = _verify(bundle, trust, tmp_path)
    assert report.checks["board.entry"].detail == "receipt used another verifier command"
    assert (report.verdict, pins(report)) == (
        "REFUSED",
        [row(second, "registry", None, "unconfirmed")],
    )
    # A caller's contradicting pin is shown next to the registry pin that it contradicts.
    odd = _pin(second).model_copy(update={"base_sha": "a" * 40})
    report = _verify(bundle, replace(trust, board_problem_pins=(odd,)), tmp_path)
    assert pins(report) == [
        row(second, "argument", odd, "unconfirmed"),
        row(second, "registry", None, "unconfirmed"),
    ]
    # Whatever the board names, only exact public IDs of this pack are looked up and printed.
    for name in ("Canary", f"{second} ", second.upper(), ["Canary"], {"Canary": 1}, None, 7):
        entries[1] = copy.deepcopy(entries[1])
        entries[1]["receipt"]["problem_id"] = name
        for board in (_raw_board(entries), {"entries": entries}, {"entries": [name]}, [name]):
            report = _verify(replace(bundle, board=board), trust, tmp_path)
            assert (report.verdict, pins(report)) == ("REFUSED", []), name


def test_a_problem_pin_that_causes_a_refusal_is_reported(tmp_path: Path) -> None:
    postings, first = _pin(f"{CPU}:postings"), _pin(FAST)
    wrong = first.model_copy(update={"base_sha": "a" * 40})
    for pack, name, offered, sources in (
        (CPU, LEDGER, (postings,), ["argument"]),
        (CPU, LEDGER, (_pin(LEDGER), postings), ["argument", "argument"]),
        (CPU, LEDGER, (_pin(LEDGER), first), ["argument", "argument"]),
        (FAST, FAST, (wrong,), ["argument", "registry"]),
    ):
        report = _verify(_bundle(pack, name), _trust(pack, name, problem_pins=offered), tmp_path)
        rows = cast("list[dict[str, str]]", report.trusted["problem_pins"])
        assert report.verdict == "REFUSED"
        assert [row["source"] for row in rows] == sources
        assert {row["status"] for row in rows} == {"unconfirmed"}
        listed = {(row["problem_id"], row["base_sha"]) for row in rows}
        assert {(pin.problem_id, pin.base_sha) for pin in offered} <= listed


# --- files and output -------------------------------------------------------


@pytest.mark.parametrize("name", list(sbv.MAX_FILE_BYTES))
def test_unsafe_files_are_refused(name: str, tmp_path: Path) -> None:
    trust = _trust(FAST, FAST, board_public_key=BOARD_KEY.public_key_hex)
    root = _bundle(FAST, FAST, board=True).write(tmp_path / "bundle")
    path = root / name
    data = path.read_bytes()
    outside = tmp_path / "outside"
    _put(outside, data)
    for make in (
        lambda: path.symlink_to(outside),
        lambda: os.mkfifo(path),
        path.mkdir,
        lambda: _put(path, data + b" " * sbv.MAX_FILE_BYTES[name]),
    ):
        path.unlink()
        make()
        report = sbv.verify_bundle(root, trust)
        assert (report.verdict, report.checks["bundle.files"].status) == ("REFUSED", "FAIL")
        if path.is_dir():
            path.rmdir()
            path.touch()


def test_unknown_files_and_linked_directories_are_refused(tmp_path: Path) -> None:
    root = _bundle(FAST, FAST).write(tmp_path / "bundle")
    link = tmp_path / "link"
    link.symlink_to(root)
    for bad in (link, tmp_path / "missing", root / sbv.PATCH_FILE, root / ".." / "bundle"):
        with pytest.raises(sbv.BundleInputError):
            sbv.verify_bundle(bad, _trust(FAST, FAST))
    _put(root / "public_key.hex", b"")
    assert sbv.verify_bundle(root, _trust(FAST, FAST)).verdict == "REFUSED"


HOSTILE = "\x1b[31mCanary|`<img>"


@pytest.mark.parametrize("name", [sbv.CLAIMS_FILE, sbv.RECEIPT_FILE])
def test_ambiguous_or_hostile_json_is_refused_without_quoting_it(name: str, tmp_path: Path) -> None:
    root = _bundle(FAST, FAST).write(tmp_path / "bundle")
    text = (root / name).read_text()
    key = json.dumps(HOSTILE)
    bad_texts = [
        "",
        "[]",
        "null",
        "[" * 100_000,
        text[:-1] + f", {key}: 1}}",
        text[:-1] + ', "problem_id": "x"}',
        text.replace(f'"{FAST}"', key),
        text.replace(f'"{FAST}"', '"\\ud800"'),
    ]
    if name == sbv.RECEIPT_FILE:
        bad_texts += [
            text.replace('"metric_value": 1.5', f'"metric_value": {token}')
            for token in ("NaN", "Infinity", "1e999", "1" + "0" * 400, "1" * 5000, '"1.5"', "true")
        ]
        bad_texts += [text[:-1] + ', "held_out": true}', text[:-1] + ', "split": "held_out"}']
    for bad in bad_texts:
        assert bad != text
        _put(root / name, bad.encode())
        report = sbv.verify_bundle(root, _trust(FAST, FAST))
        assert report.verdict == "REFUSED", bad[:80]
        output = sbv.render_json(report) + sbv.render_markdown(report)
        assert "Canary" not in output and "\x1b" not in output
    _put(root / name, b"\xff\xfe")
    assert sbv.verify_bundle(root, _trust(FAST, FAST)).verdict == "REFUSED"


def test_an_empty_patch_is_refused(tmp_path: Path) -> None:
    bundle = replace(_bundle(FAST, FAST, _receipt(FAST, patch="\n")), patch=b"\n")
    report = _verify(bundle, _trust(FAST, FAST), tmp_path)
    assert (report.verdict, report.checks["patch.digest"].detail) == (
        "REFUSED",
        "the patch has no content",
    )


def test_a_report_without_every_check_is_never_admitted() -> None:
    report = sbv.Report(trusted={})
    assert report.verdict == "INCOMPLETE"
    for name in sbv.CHECKS:
        report.set(name, "PASS", "")
    assert report.verdict == "ADMITTED"
    for name in sbv.CHECKS:
        for status in ("FAIL", "MISSING", "NOT_SUPPLIED"):
            checks = {**report.checks, name: sbv.Check(status, "")}
            verdict = sbv.Report(trusted={}, checks=checks).verdict
            optional = name == "board.entry" and status == "NOT_SUPPLIED"
            assert verdict == (
                "REFUSED" if status == "FAIL" else "ADMITTED" if optional else "INCOMPLETE"
            )
        rest = {key: value for key, value in report.checks.items() if key != name}
        assert sbv.Report(trusted={}, checks=rest).verdict == "INCOMPLETE"
    assert sbv.Report(trusted={}, checks={}).verdict == "INCOMPLETE"


def test_output_is_deterministic_private_and_never_overwritten(tmp_path: Path) -> None:
    root = _bundle(FAST, FAST).write(tmp_path / "bundle")
    outputs: list[tuple[bytes, bytes]] = []
    for name in ("one", "two"):
        out = tmp_path / name
        sbv.publish(sbv.verify_bundle(root, _trust(FAST, FAST)), out)
        assert {path.name for path in out.iterdir()} == {sbv.REPORT_JSON, sbv.REPORT_MARKDOWN}
        assert out.stat().st_mode & 0o777 == 0o700
        pair = (out / sbv.REPORT_JSON).read_bytes(), (out / sbv.REPORT_MARKDOWN).read_bytes()
        assert json.loads(pair[0])["markdown_sha256"] == hashlib.sha256(pair[1]).hexdigest()
        outputs.append(pair)
    assert outputs[0] == outputs[1]
    text = b"".join(outputs[0]).decode()
    assert "SECRET-PATCH" not in text and str(tmp_path) not in text and str(ROOT) not in text

    report = sbv.verify_bundle(root, _trust(FAST, FAST))
    for name in (sbv.REPORT_JSON, sbv.REPORT_MARKDOWN):
        out = tmp_path / f"taken-{name}"
        out.mkdir()
        _put(out / name, b"old")
        with pytest.raises(sbv.BundleInputError, match="already"):
            sbv.publish(report, out)
        assert [(p.name, p.read_bytes()) for p in out.iterdir()] == [(name, b"old")]
    linked = tmp_path / "linked"
    linked.symlink_to(tmp_path / "one")
    dangling = tmp_path / "dangling"
    dangling.symlink_to(tmp_path / "nowhere")
    before = sorted(path.name for path in tmp_path.iterdir())
    for bad in (
        linked,
        linked / "new",
        dangling,
        tmp_path / "missing" / "new",
        root / sbv.PATCH_FILE,
        root / sbv.PATCH_FILE / "new",
        tmp_path / "one" / "..",
        tmp_path / "one" / ".." / "new",
        tmp_path / "cut\0short",
        Path("/"),
    ):
        with pytest.raises(sbv.BundleInputError):
            sbv.publish(report, bad)
    assert sorted(path.name for path in tmp_path.iterdir()) == before


def _assert_pair(out: Path) -> None:
    assert {path.name for path in out.iterdir()} == {sbv.REPORT_JSON, sbv.REPORT_MARKDOWN}
    digest = hashlib.sha256((out / sbv.REPORT_MARKDOWN).read_bytes()).hexdigest()
    assert json.loads((out / sbv.REPORT_JSON).read_text())["markdown_sha256"] == digest


# publish() flushes the Markdown, the JSON and the staging directory, renames, then flushes the
# parent directory.
BEFORE_COMMIT = ("fsync-1", "fsync-2", "fsync-3", "rename")


@pytest.mark.parametrize("error", [OSError(28, "disk full"), KeyboardInterrupt()])
@pytest.mark.parametrize("step", BEFORE_COMMIT)
def test_a_failure_before_the_rename_exposes_nothing(
    step: str, error: BaseException, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    report, out = sbv.Report(trusted={}), tmp_path / "out"
    real_fsync, real_place = os.fsync, sbv.atomic_place_new
    seen: list[str] = []

    def reach(name: str) -> None:
        seen.append(name)
        # What a concurrent reader can see: no output, only one private staging directory.
        assert not os.path.lexists(out)
        (staging,) = tmp_path.iterdir()
        assert staging.name.startswith(".") and staging.stat().st_mode & 0o777 == 0o700
        if name == step:
            raise error

    def fsync(fd: int) -> None:
        reach(f"fsync-{len(seen) + 1}")
        real_fsync(fd)

    def place(staging: Path, output: Path) -> None:
        _assert_pair(staging)
        reach("rename")
        real_place(staging, output)

    with monkeypatch.context() as patch:
        patch.setattr(os, "fsync", fsync)
        patch.setattr(sbv, "atomic_place_new", place)
        expected = sbv.BundleInputError if isinstance(error, OSError) else KeyboardInterrupt
        with pytest.raises(expected):
            sbv.publish(report, out)
    assert seen == list(BEFORE_COMMIT[: BEFORE_COMMIT.index(step) + 1])
    assert list(tmp_path.iterdir()) == []
    sbv.publish(report, out)
    _assert_pair(out)
    assert list(tmp_path.iterdir()) == [out]


KILLED_PUBLISH = """
import os
import signal
import sys
from pathlib import Path
source, out, step = sys.argv[1:]
sys.path.insert(0, source)
from swarmlab.mcp import submission_bundle_verifier as sbv
real_fsync = os.fsync
count = 0
def kill(*_):
    os.kill(os.getpid(), signal.SIGKILL)
def fsync(fd):
    global count
    count += 1
    if step == f'fsync-{count}':
        kill()
    real_fsync(fd)
os.fsync = fsync
if step == 'rename':
    sbv.atomic_place_new = kill
sbv.publish(sbv.Report(trusted={}), Path(out))
"""


@pytest.mark.parametrize("step", [*BEFORE_COMMIT, "fsync-4"])
def test_a_killed_process_never_leaves_half_a_verdict(step: str, tmp_path: Path) -> None:
    out = tmp_path / "out"
    done = subprocess.run(
        [sys.executable, "-B", "-I", "-", str(ROOT / "src"), str(out), step],
        input=KILLED_PUBLISH,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert done.returncode == -signal.SIGKILL, done.stderr
    if step == "fsync-4":  # After the rename: the pair is complete.
        assert list(tmp_path.iterdir()) == [out]
    else:
        (staging,) = tmp_path.iterdir()
        assert staging.name.startswith(".") and staging.stat().st_mode & 0o777 == 0o700
        sbv.publish(sbv.Report(trusted={}), out)
    _assert_pair(out)


def test_the_rename_never_replaces_a_directory_made_meanwhile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out, real_place = tmp_path / "out", sbv.atomic_place_new

    def race(staging: Path, output: Path) -> None:
        out.mkdir()  # A plain rename would replace this empty directory.
        real_place(staging, output)

    monkeypatch.setattr(sbv, "atomic_place_new", race)
    with pytest.raises(sbv.BundleInputError, match="already exists"):
        sbv.publish(sbv.Report(trusted={}), out)
    assert (list(tmp_path.iterdir()), list(out.iterdir())) == ([out], [])


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="needs /proc/self/fd")
def test_a_swapped_parent_does_not_redirect_the_rename(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    parent, moved, real_place = tmp_path / "parent", tmp_path / "moved", sbv.atomic_place_new
    parent.mkdir()

    def swap(staging: Path, output: Path) -> None:
        parent.rename(moved)
        parent.mkdir()
        real_place(staging, output)

    monkeypatch.setattr(sbv, "atomic_place_new", swap)
    sbv.publish(sbv.Report(trusted={}), parent / "out")
    assert list(parent.iterdir()) == []
    _assert_pair(moved / "out")


def test_a_failed_flush_after_the_rename_keeps_the_complete_pair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out, real_fsync = tmp_path / "out", os.fsync

    def fsync(fd: int) -> None:
        if out.exists():
            raise OSError(5, "input/output error")
        real_fsync(fd)

    monkeypatch.setattr(os, "fsync", fsync)
    with pytest.raises(sbv.BundleInputError, match="was published, but"):
        sbv.publish(sbv.Report(trusted={}), out)
    assert list(tmp_path.iterdir()) == [out]
    _assert_pair(out)


# --- layer isolation --------------------------------------------------------

AIRGAP_PROBE = """
import runpy
import sys
target, *arguments = sys.argv[1:]
code = 0
if target.endswith('.py'):
    sys.path.insert(0, target.rpartition('/')[0])
    sys.argv = [target, *arguments]
    try:
        runpy.run_path(target, run_name='__main__')
    except SystemExit as exc:
        code = exc.code
else:
    sys.path.insert(0, arguments[0])
    __import__(target)
forbidden = {'swarmlab.cluster', 'swarmlab.harness'}
loaded = sorted(name for name in sys.modules if '.'.join(name.split('.')[:2]) in forbidden)
assert 'swarmlab.mcp.submission_bundle_verifier' in sys.modules
assert not loaded, loaded
raise SystemExit(code)
"""


def _probe(*args: str | Path) -> None:
    """Run in a fresh isolated interpreter: this process has already loaded every layer."""
    done = subprocess.run(
        [sys.executable, "-B", "-I", "-", *map(str, args)],
        input=AIRGAP_PROBE,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
        cwd="/",
    )
    assert done.returncode == 0, done.stderr


def test_module_never_loads_the_cluster_or_harness() -> None:
    _probe("swarmlab.mcp.submission_bundle_verifier", ROOT / "src")


@pytest.mark.slow
def test_cli_never_loads_the_cluster_or_harness(tmp_path: Path) -> None:
    """A complete admission, so that an import made late in the run counts too."""
    _probe(SCRIPT, "--help")
    root = _bundle(FAST, FAST, board=True).write(tmp_path / "bundle")
    out = tmp_path / "out"
    args: list[str | Path] = ["--bundle", root, "--out-dir", out, "--as-of", str(NOW)]
    args += ["--witness-public-key", WITNESS_KEY.public_key_hex]
    args += ["--board-public-key", BOARD_KEY.public_key_hex]
    _probe(SCRIPT, *args)
    assert json.loads((out / sbv.REPORT_JSON).read_text())["verdict"] == "ADMITTED"


# --- command line -----------------------------------------------------------


def _run(*args: str | Path, script: Path = SCRIPT) -> subprocess.CompletedProcess[str]:
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    done = subprocess.run(
        [sys.executable, "-B", str(script), *map(str, args)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
        cwd="/",
        env=env,
    )
    output = done.stdout + done.stderr
    assert "Traceback" not in output and "Canary" not in output and "\x1b" not in output
    return done


@pytest.mark.slow
def test_cli_from_another_directory(tmp_path: Path) -> None:
    done = _run("--help")
    assert (done.returncode, "INCOMPLETE" in done.stdout) == (0, True)
    root = _bundle(CPU, LEDGER, board=True).write(tmp_path / "bundle")
    pin = _pin(LEDGER)
    base: list[str | Path] = ["--bundle", root, "--as-of", str(NOW)]
    key = ["--witness-public-key", WITNESS_KEY.public_key_hex]
    pins = ["--problem-pin", f"{LEDGER}={pin.command_sha256}:{pin.base_sha}"]
    board = ["--board-public-key", BOARD_KEY.public_key_hex]
    for index, (args, code, verdict) in enumerate(
        [
            ([*base, *key, *pins, *board], 0, "ADMITTED"),
            ([*base, *pins, *board], 2, "INCOMPLETE"),
            ([*base, *key, *board], 2, "INCOMPLETE"),
            ([*base, *key, *pins, "--board-public-key", OTHER_KEY.public_key_hex], 1, "REFUSED"),
        ]
    ):
        out = tmp_path / f"out{index}"
        done = _run(*args, "--out-dir", out)
        assert (done.returncode, done.stdout.split("\n")[0]) == (code, verdict), done.stderr
        assert json.loads((out / sbv.REPORT_JSON).read_text())["verdict"] == verdict
    full = [*base, *key, *pins, *board]
    assert _run(*full, "--out-dir", tmp_path / "out0").returncode == 4


@pytest.mark.slow
def test_every_cli_option_decides(tmp_path: Path) -> None:
    """Drop or change one option at a time. Each one must reach the library."""
    limited = _receipt(LEDGER, hostile=(), evidence_level=EvidenceLevel.LIMITED)
    neighbour = f"{CPU}:postings"
    bundle = _bundle(CPU, LEDGER, limited)
    bundle.board = _raw_board(
        [_entry(CPU, limited, "Player-1"), _entry(CPU, _receipt(neighbour), "Player-2")]
    )
    root = bundle.write(tmp_path / "bundle")
    other_root = _bundle(CPU, LEDGER, _receipt(LEDGER, key=OTHER_KEY)).write(tmp_path / "other")

    def pin(name: str, base: str | None = None) -> str:
        known = _pin(name)
        return f"{name}={known.command_sha256}:{base or known.base_sha}"

    good: dict[str, list[str | Path]] = {
        "--bundle": [root],
        "--as-of": [str(NOW)],
        "--witness-public-key": [WITNESS_KEY.public_key_hex],
        "--problem-pin": [pin(LEDGER)],
        "--board-public-key": [BOARD_KEY.public_key_hex],
        "--board-problem-pin": [pin(neighbour)],
        "--min-evidence-level": ["limited"],
    }
    cases: list[tuple[dict[str, list[str | Path]], str, str]] = [
        ({}, "ADMITTED", ""),
        ({"--min-evidence-level": []}, "REFUSED", "evidence.floor"),
        ({"--min-evidence-level": ["verified_oracle"]}, "REFUSED", "evidence.floor"),
        ({"--min-evidence-level": ["replicated"]}, "REFUSED", "evidence.floor"),
        ({"--min-evidence-level": ["untested"]}, "ADMITTED", ""),
        ({"--as-of": [str(NOW - 1)]}, "REFUSED", "board.entry"),
        ({"--witness-public-key": []}, "INCOMPLETE", "receipt.signer_key"),
        ({"--witness-public-key": [OTHER_KEY.public_key_hex]}, "REFUSED", "receipt.signer_key"),
        (
            {"--witness-public-key": [OTHER_KEY.public_key_hex, WITNESS_KEY.public_key_hex]},
            "ADMITTED",
            "",
        ),
        ({"--problem-pin": []}, "INCOMPLETE", "pins.problem"),
        ({"--problem-pin": [pin(LEDGER, "a" * 40)]}, "REFUSED", "pins.problem"),
        ({"--board-public-key": []}, "INCOMPLETE", "board.entry"),
        ({"--board-public-key": [OTHER_KEY.public_key_hex]}, "REFUSED", "board.entry"),
        ({"--board-problem-pin": []}, "REFUSED", "board.entry"),
        ({"--board-problem-pin": [pin(neighbour, "a" * 40)]}, "REFUSED", "board.entry"),
        ({"--bundle": [other_root]}, "REFUSED", "receipt.signer_key"),
    ]
    codes = {"ADMITTED": 0, "REFUSED": 1, "INCOMPLETE": 2}
    for index, (change, verdict, check) in enumerate(cases):
        out = tmp_path / f"out{index}"
        options = {**good, **change}
        args = [part for name, values in options.items() for v in values for part in (name, v)]
        done = _run(*args, "--out-dir", out)
        payload = json.loads((out / sbv.REPORT_JSON).read_text())
        assert (done.returncode, payload["verdict"]) == (codes[verdict], verdict), change
        failed = {row["id"] for row in payload["checks"] if row["status"] in ("FAIL", "MISSING")}
        assert check in failed if check else not failed, change
        floor = [*options["--min-evidence-level"], "verified_oracle"][0]
        assert payload["trusted"]["min_evidence_level"]["value"] == floor
        assert payload["trusted"]["as_of"]["value"] == int(str(options["--as-of"][0]))
        assert payload["trusted"]["witness_public_keys"]["values"] == sorted(
            map(str, options["--witness-public-key"])
        )


@pytest.mark.slow
def test_cli_never_quotes_bad_arguments(tmp_path: Path) -> None:
    root = _bundle(FAST, FAST).write(tmp_path / "bundle")
    out = tmp_path / "out"
    good: list[str | Path] = ["--bundle", root, "--out-dir", out, "--as-of", str(NOW)]
    for args in (
        [],
        [*good, HOSTILE],
        [*good, f"--{HOSTILE}"],
        [*good, "--as-of", HOSTILE],
        [*good, "--as-of", "-1"],
        [*good, "--problem-pin", HOSTILE],
        [*good, "--problem-pin", f"{OSS}:ledger={'0' * 64}:{'0' * 40}"],
        [*good, "--min-evidence-level", HOSTILE],
        [*good, "--witness-public-key", HOSTILE],
        [*good, "--bundle", tmp_path / HOSTILE],
        [*good, "--out-dir", root],
        [*good, "--out-dir", root / "new"],
        [*good, "--out-dir", tmp_path / HOSTILE / "new"],
    ):
        done = _run(*args)
        assert (done.returncode, done.stdout) == (4, ""), args
        assert done.stderr.startswith("error: ")
    assert list(tmp_path.iterdir()) == [root]
    assert sorted(path.name for path in root.iterdir()) == [
        "bundle.json",
        "patch.diff",
        "receipt.json",
    ]


@pytest.mark.slow
def test_cli_refuses_a_checkout_whose_locks_do_not_verify(tmp_path: Path) -> None:
    checkout = tmp_path / "checkout"
    for name in ("src", "scripts", "problems"):
        shutil.copytree(ROOT / name, checkout / name)
    root = _bundle(FAST, FAST).write(tmp_path / "bundle")
    args: list[str | Path] = ["--bundle", root, "--as-of", str(NOW)]
    args += ["--witness-public-key", WITNESS_KEY.public_key_hex, "--out-dir"]
    outs = [tmp_path / "clean", tmp_path / "drifted"]
    script = checkout / "scripts" / SCRIPT.name
    assert _run(*args, outs[0], script=script).returncode == 0
    # Drift in another pack: the bundle's own pins still match.
    _put(checkout / "problems" / "flashprove" / "lock.json", b"{}")
    done = _run(*args, outs[1], script=script)
    assert (done.returncode, "locks do not verify" in done.stderr) == (4, True)
    assert not outs[1].exists()
