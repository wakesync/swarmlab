"""Sign and check public ``arena-snapshot-v1`` files built from Witness receipts.

The wire format is the one read by ``swarmlab.telemetry.arena_board_verifier``. This
layer may not import telemetry, so tests/test_arena_board_signer.py signs snapshots here
and verifies them there. A snapshot covers one public problem pack. Admission is an
allowlist: a problem that is not listed in ``PUBLIC_PACKS`` cannot be published,
whatever its receipt says.

What the signatures do not prove:

- The board key alone vouches for ``contributor``. No Witness signature covers it.
- The format has no field for the verifier command and base commit. The receipts carry
  them, but for packs without a fixed pin the reader must supply the expected values.
- An old, genuine snapshot still verifies. Readers must bound ``snapshot_time``.
"""

from __future__ import annotations

import errno
import json
import math
import os
import re
import secrets
import stat
import unicodedata
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, NoReturn, Self, cast

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from swarmlab.contracts import (
    MetricDirection,
    SandboxKind,
    Verdict,
    VerificationReceipt,
    canonical_json,
    receipt_id_matches_content,
    sha256_text,
)
from swarmlab.contracts.ed25519 import Ed25519KeyPair, keypair_from_seed, verify
from swarmlab.contracts.models import verify_receipt_signature
from swarmlab.contracts.secret_guard import refuse_symlinks_in_path
from swarmlab.mcp.receipts import no_duplicates, signing_bytes

SNAPSHOT_DOMAIN = b"swarmlab:arena-snapshot:v1"

# Both limits are those of the offline verifier.
MAX_SNAPSHOT_BYTES = 4 * 1024 * 1024
MAX_ENTRIES = 512
MAX_RECEIPTS_BYTES = 16 * 1024 * 1024
MAX_PACK_FILE_BYTES = 1024 * 1024
_MAX_KEY_BYTES = 256
_MAX_DEPTH = 16
_MAX_METRICS = 128

_HEX64 = r"^[0-9a-f]{64}$"
_HEX64_RE = re.compile(r"[0-9a-f]{64}", re.ASCII)
_SAFE_TEXT_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}", re.ASCII)
_METRIC_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_.-]{0,63}", re.ASCII)
_CONTRIBUTOR_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9-]{0,31}", re.ASCII)
_MAX_WIRE_PROBLEM_ID_LEN = 128
_WIRE_PROBLEM_SEGMENT = r"[a-z0-9](?:[a-z0-9_-]|\.[a-z0-9])*"
_WIRE_PROBLEM_ID_RE = re.compile(
    rf"^{_WIRE_PROBLEM_SEGMENT}(?::{_WIRE_PROBLEM_SEGMENT})*$", re.ASCII
)


def _is_valid_wire_problem_id(problem_id: str) -> bool:
    return (
        1 <= len(problem_id) <= _MAX_WIRE_PROBLEM_ID_LEN
        and _WIRE_PROBLEM_ID_RE.fullmatch(problem_id) is not None
    )


class BoardSignerError(ValueError):
    """A receipt, snapshot, key or path was refused. Messages never quote the input."""


# ---------------------------------------------------------------------------
# Public pack membership
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PublicProblem:
    """One publishable problem. Missing pins must be supplied by the operator."""

    direction: MetricDirection
    command_sha256: str | None = None
    base_sha: str | None = None


_MIN = MetricDirection.MINIMIZE
_MAX = MetricDirection.MAXIMIZE
_FP2_BASE = "12e02cc2c09834385fe202cb0fd27a4ec8ac4adf"
_GOLF_BASE = "2cd59c35e476e9280d63cc929d7e83a7658b3592"
_PRIZE_BASE = "99fd12caf99385d85932f4c3e3d5b7f77000be69"


def _open_tasks(prefix: str, names: str) -> dict[str, PublicProblem]:
    return {prefix + name: PublicProblem(_MAX) for name in names.split()}


# Explicit membership, by pack directory name. Held-out tasks are deliberately absent.
# This layer may not import the adapters, so tests/test_arena_board_signer.py compares
# the table with them and fails when a pack, split, direction, command or base changes.
PUBLIC_PACKS: Mapping[str, Mapping[str, PublicProblem]] = {
    "algo-opt-pack-v1": _open_tasks(
        "algo-opt-pack-v1:",
        "suffix_match graph_scc inversion_rank interval_union sparse_matmul huffman_pack "
        "rle_bitmap astar_grid consistent_hash_ring lca_tree knapsack_dp trie_prefix "
        "crc_table radix_join voronoi_nn regex_nfa",
    ),
    "cpu-perf-regression-v1": _open_tasks(
        "cpu-perf-regression-v1:",
        "postings rolling frequency lru routing ledger alerts scheduler",
    ),
    "rust-perf-pack-v1": _open_tasks(
        "rust-perf-pack-v1:",
        "parents intersection field_pairs dot trailers radix scan root "
        "frames rolling_xor powers runs",
    ),
    "oss-ticket-pack-v1": _open_tasks(
        "oss-ticket-pack-v1:",
        "query release settings backoff records patcher routes chunks",
    ),
    "dafny-repair-mini": _open_tasks(
        "dafny-repair-",
        "01-abs 02-max2 03-min2 04-clamp 05-swap 06-sum-upto 07-square-loop "
        "08-linear-search 09-array-max 10-count-pos 11-is-sorted 12-binary-search",
    ),
    "lean4-proof-mini": _open_tasks(
        "lean4-proof-",
        "01-nat-add-comm 02-nat-add-assoc 03-list-append-assoc 04-list-length-reverse "
        "05-bool-demorgan 06-nat-mul-zero 07-option-map-comp",
    ),
    "flashprove": {"flashprove-cpu-verifier": PublicProblem(_MIN)},
    "fp2-proved-fast-cpu": {
        "fp2-proved-fast-cpu": PublicProblem(
            _MIN, "ab7d5dad26e9f94900edf74f68b6f454994bfd95390dea12265ab1f5e104c726", _FP2_BASE
        )
    },
    "fp2-verifier-indexer-cpu": {
        "fp2-verifier-indexer-cpu": PublicProblem(
            _MIN, "08530406ac280c7811a655f142fa18a8a0d47c439a2803958dfb10829b844bee", _FP2_BASE
        )
    },
    "fp2-proved-core-verified": {
        "fp2-proved-core-verified": PublicProblem(
            _MIN, "33fd43476d1a9ff7623f3642364c92842964dcad1fdb82c1e59b9cfd053c819c", _FP2_BASE
        )
    },
    "fp2-planner-protocol-opt": {
        "fp2-planner-protocol-opt": PublicProblem(
            _MIN, "c6fcf611ce375670a782ed6bce429133c1e4068bee177a699c529cf9d8e3f710", _FP2_BASE
        )
    },
    "fp2-gpu-prover-h100": {
        "fp2-gpu-prover-h100": PublicProblem(
            _MAX, "44f0f1e8efb54a062db1438c7140041864e3d6c6dda66747208749a56f313e87", _FP2_BASE
        )
    },
    "yukon-commit-golf": {
        "yukon-commit-golf": PublicProblem(
            _MIN, "21d6c81ccedbd31dfc2582144112eb65fae862fcaf70afaca1fda5d223e713b6", _GOLF_BASE
        ),
        "yukon-commit-golf-commit-golf-64-32-product": PublicProblem(
            _MIN, "9b9e3f205fb0eb40cd0752ad38d9bd6403bec435234bd5f0cf6431293e336da9", _GOLF_BASE
        ),
        "yukon-commit-golf-commit-golf-96-32-pareto": PublicProblem(
            _MIN, "95dbcb7e9cbd9b8ec45e3633ca2248f0de3a254be5239b022c01aa6ad2b58b5d", _GOLF_BASE
        ),
        "yukon-commit-golf-commit-golf-96-32-product": PublicProblem(
            _MIN, "eeb67bec856a824538f4e39a1bcf1b44b7fdd46bb86e865371269957fc0dea56", _GOLF_BASE
        ),
        "yukon-commit-golf-pareto": PublicProblem(
            _MIN, "eb54426081328cc63049b418021d7887874054c9e5f4dd8068e1f6f3880a8bed", _GOLF_BASE
        ),
        "yukon-commit-golf-product": PublicProblem(
            _MIN, "d334219e5ab2b1bf9d09daa75a3b865cc28866cb3550397e109fc38943bfb78a", _GOLF_BASE
        ),
    },
    "yukon-consensus-fast": {
        "yukon-consensus-fast": PublicProblem(
            _MIN,
            "3d15db0051715a7376277dbf72d14d8caa79f3d2fc71f4637093eee7a087c116",
            "4324f3d69b5fc155594e0782e3b9340a6e58491a",
        )
    },
    "yukon-proximity-prize": {
        "yukon-proximity-prize": PublicProblem(
            _MAX, "0bce0d2424f6bb031ea5b8056d4cb440362a4904df0e254a0c1261fae18cafa3", _PRIZE_BASE
        ),
        "yukon-proximity-prize-irs-reduction-threshold-lower": PublicProblem(
            _MAX, "624cfa1e826094cfbe0dbf295b9d1a8e9feccde6037826b0311df160a9249174", _PRIZE_BASE
        ),
        "yukon-proximity-prize-irs-reduction-threshold-upper": PublicProblem(
            _MIN, "938e4a5f212d7c95779bc6ecf0e38b408fc0505f295212215afd3811d2e16561", _PRIZE_BASE
        ),
        "yukon-proximity-prize-binary-irs-reduction-threshold-upper": PublicProblem(
            _MIN, "eaac40a8f88d7250f5bfbaeb72cb032acf2cf94113b27a7638b64b0808a96292", _PRIZE_BASE
        ),
    },
}


# ---------------------------------------------------------------------------
# Signed records
# ---------------------------------------------------------------------------


class _Record(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True, extra="forbid", allow_inf_nan=False)


class ProblemPin(_Record):
    """The exact verifier command and base commit that every admitted receipt used."""

    problem_id: str = Field(
        min_length=1, max_length=_MAX_WIRE_PROBLEM_ID_LEN, pattern=_WIRE_PROBLEM_ID_RE.pattern
    )
    direction: MetricDirection
    command_sha256: str = Field(pattern=_HEX64)
    base_sha: str = Field(pattern=r"^[0-9a-f]{7,64}$")


class PackPins(_Record):
    """File digests. ``pack_sha256`` is of manifest.json, or lock.json without one."""

    pack_id: str
    pack_sha256: str = Field(pattern=_HEX64)
    lock_sha256: str = Field(pattern=_HEX64)


class ArenaEntry(_Record):
    track: Literal["open_arena"]
    pack_id: str
    pack_sha256: str = Field(pattern=_HEX64)
    lock_sha256: str = Field(pattern=_HEX64)
    direction: MetricDirection
    contributor: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9-]{0,31}$")
    receipt: VerificationReceipt


class SignedArenaSnapshot(_Record):
    """``snapshot_time`` is in Unix seconds. ``entries`` are sorted by receipt ID."""

    version: Literal["arena-snapshot-v1"]
    snapshot_time: int = Field(ge=0, le=253402300799)
    entries: tuple[ArenaEntry, ...] = Field(min_length=1, max_length=MAX_ENTRIES)
    signature_hex: str = Field(pattern=r"^[0-9a-f]{128}$")


@dataclass(frozen=True)
class ArenaRow:
    """One receipt offered for publication under a public contributor handle."""

    receipt: VerificationReceipt
    contributor: str


# ---------------------------------------------------------------------------
# Strict JSON and the public firewall
# ---------------------------------------------------------------------------


def _reject_constant(_token: str) -> NoReturn:
    raise ValueError("non-finite number")


def _exact_float(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        raise ValueError("non-finite number")
    # A nonzero held-out counter must not underflow to an exempt zero.
    if value == 0 and re.search("[1-9]", token.lower().partition("e")[0]):
        raise ValueError("numeric underflow")
    return value


def loads_strict(text: str) -> object:
    """Parse JSON, refusing duplicate keys and numbers a float cannot hold."""
    try:
        return json.loads(
            text,
            object_pairs_hook=no_duplicates,
            parse_constant=_reject_constant,
            parse_float=_exact_float,
        )
    except (ValueError, RecursionError):
        raise BoardSignerError("malformed JSON") from None


def _parse_model[M: BaseModel](model: type[M], raw: object, label: str) -> M:
    try:
        parsed = model.model_validate_json(json.dumps(raw, allow_nan=False), strict=True)
        # Pydantic reads an integer too large for a float as infinity. This refuses it.
        canonical_json(parsed)
        return parsed
    except ValidationError as exc:
        # Error locations can hold keys from the input. Name only our own fields.
        tops = {error["loc"][0] for error in exc.errors(include_input=False) if error["loc"]}
        known = [name for name in model.model_fields if name in tops]
        raise BoardSignerError(
            f"invalid {label}: {', '.join(known) or 'does not match the schema'}"
        ) from None
    except (ValueError, TypeError, OverflowError, RecursionError):
        raise BoardSignerError(f"invalid {label}: unusable value") from None


_MUST_BE_FALSE = frozenset(
    [
        "heldout",
        "nevertrain",
        "quarantined",
        "forkquarantined",
        "gym",
        "isgym",
        "evalonly",
        "private",
        "nonpublic",
        "restricted",
    ]
)
_MUST_BE_TRUE = frozenset({"public", "ispublic"})
_MUST_BE_PUBLIC = frozenset({"split", "datasetsplit", "visibility", "audience"})
_PUBLIC_LABELS = frozenset({"public", "arena", "openarena"})
_BAD_SUBSTRINGS = ("heldout", "nevertrain", "quarantin", "nonpublic", "evalonly")
# The offline verifier refuses these at the start of any word, camelCase included. A test
# keeps the two patterns equal, so nothing is signed that the verifier would refuse.
_MARKERS = (
    "gym",
    "heldout",
    "holdout",
    "nevertrain",
    "quarantin",
    "closedmodelnongym",
    "closedfrontierquarantined",
    "evalonly",
    "donottrain",
)
_MARKER_RE = re.compile(
    r"(?:(?<![A-Za-z0-9])|(?<=[a-z0-9])(?=[A-Z]))(?i:"
    + "|".join(r"[^a-z0-9]*".join(word) for word in _MARKERS)
    + ")"
)
_POOL_COUNTERS = ("heldout_used", "heldout_pool_size")


def _squeeze(text: str) -> str:
    """Give ``held_out``, ``held-out`` and ``heldOut`` one spelling."""
    return re.sub(r"[^a-z0-9]", "", unicodedata.normalize("NFKC", text).lower())


def assert_public(value: object, context: str = "record", path: tuple[str, ...] = ()) -> None:
    """Refuse held-out, Gym, quarantined or non-public labels anywhere in ``value``.

    The one exception matches the offline verifier: ``receipt.metrics`` may hold both
    held-out pool counters when both are numeric zero, meaning no pool was used.
    """
    if len(path) > _MAX_DEPTH:
        raise BoardSignerError(f"{context}: nested too deeply")
    if isinstance(value, str):
        squeezed = _squeeze(value)
        if (
            squeezed in _MUST_BE_FALSE
            or any(bad in squeezed for bad in _BAD_SUBSTRINGS)
            or _MARKER_RE.search(unicodedata.normalize("NFKC", value))
        ):
            raise BoardSignerError(f"{context}: restricted label")
    elif isinstance(value, Mapping):
        fields = cast("Mapping[str, object]", value)
        empty_pool = path == ("receipt", "metrics") and all(
            type(fields.get(name)) in (int, float) and fields[name] == 0 for name in _POOL_COUNTERS
        )
        for key, item in fields.items():
            if empty_pool and key in _POOL_COUNTERS:
                continue
            name = _squeeze(key)
            if name in _MUST_BE_FALSE:
                if item is not False:
                    raise BoardSignerError(f"{context}: restricted flag {name}")
                continue
            assert_public(key, context, (*path, key))
            if name in _MUST_BE_TRUE and item is not True:
                raise BoardSignerError(f"{context}: row is not public")
            if name in _MUST_BE_PUBLIC and not (
                isinstance(item, str) and _squeeze(item) in _PUBLIC_LABELS
            ):
                raise BoardSignerError(f"{context}: non-public {name}")
            assert_public(item, context, (*path, key))
    elif isinstance(value, list | tuple):
        for item in cast("Sequence[object]", value):
            assert_public(item, context, (*path, "[]"))


# Labels a wrapper may carry next to the receipt. They are checked, then dropped.
_WRAPPER_LABELS = frozenset(
    [
        "public",
        "is_public",
        "split",
        "visibility",
        "held_out",
        "never_train",
        "quarantined",
        "fork_quarantined",
        "gym",
        "tags",
        "problem_pack",
    ]
)


def _check_wrapper(raw: Mapping[str, object], payload: set[str], pack: str, context: str) -> None:
    if unknown := set(raw) - payload - _WRAPPER_LABELS:
        raise BoardSignerError(f"{context}: {len(unknown)} unknown field(s)")
    if raw.get("problem_pack", pack) != pack:
        raise BoardSignerError(f"{context}: row belongs to another pack")


def _parse_row(raw: object, pack: str, context: str) -> ArenaRow:
    if not isinstance(raw, dict):
        raise BoardSignerError(f"{context}: expected a JSON object")
    row = cast("dict[str, object]", raw)
    contributor = row.get("contributor")
    if "receipt" not in row or not isinstance(contributor, str):
        raise BoardSignerError(f"{context}: needs a receipt and a contributor")
    assert_public(row, context)
    _check_wrapper(row, {"receipt", "contributor"}, pack, context)
    return ArenaRow(
        _parse_model(VerificationReceipt, row["receipt"], f"{context} receipt"), contributor
    )


def parse_rows(text: str, *, problem_pack: str) -> list[ArenaRow]:
    """Parse a JSON array, a ``{"receipts": [...]}`` object, one row, or JSONL.

    A row is ``{"receipt": <Witness receipt>, "contributor": <public handle>}``.
    One bad row refuses the whole input.
    """
    lines = [line for line in text.split("\n") if line.strip()]
    if not lines:
        raise BoardSignerError("no receipts in input")
    items: list[object]
    try:
        whole = loads_strict(text)
    except BoardSignerError:
        if len(lines) == 1 or text.lstrip().startswith("["):
            raise
        items = [loads_strict(line) for line in lines]
    else:
        items = cast("list[object]", whole) if isinstance(whole, list) else [whole]
        if isinstance(whole, dict) and "receipts" in whole:
            envelope = cast("dict[str, object]", whole)
            inner = envelope.pop("receipts")
            assert_public(envelope, "envelope")
            _check_wrapper(envelope, set(), problem_pack, "envelope")
            if not isinstance(inner, list):
                raise BoardSignerError("receipts must be a JSON array")
            items = cast("list[object]", inner)
    return [_parse_row(item, problem_pack, f"row {i}") for i, item in enumerate(items, 1)]


# ---------------------------------------------------------------------------
# Admission, shared by signing and verification
# ---------------------------------------------------------------------------


def _hex_key(value: str, label: str) -> str:
    if not _HEX64_RE.fullmatch(value):
        raise BoardSignerError(f"{label} must be 64 lowercase hex characters")
    return value


def _witness_keys(keys: Collection[str]) -> frozenset[str]:
    if isinstance(keys, str) or not keys:
        raise BoardSignerError("at least one pinned Witness public key is required")
    return frozenset(_hex_key(key, "Witness public key") for key in keys)


def _resolve_pin(pack: str, problem_id: str, offered: ProblemPin | None) -> ProblemPin:
    if not _is_valid_wire_problem_id(problem_id):
        # Mirror arena_board_verifier.Pin's segmented colon grammar and 128-char cap;
        # malformed IDs are rejected before lookup without quoting untrusted input.
        raise BoardSignerError("arena-snapshot-v1 cannot carry this problem ID")
    problem = PUBLIC_PACKS.get(pack, {}).get(problem_id)
    if problem is None:
        raise BoardSignerError("receipt is not for a public problem of this pack")
    if problem.command_sha256 is not None and problem.base_sha is not None:
        known = ProblemPin(
            problem_id=problem_id,
            direction=problem.direction,
            command_sha256=problem.command_sha256,
            base_sha=problem.base_sha,
        )
        if offered is not None and offered != known:
            raise BoardSignerError(f"{problem_id}: pin contradicts the pack registry")
        return known
    if offered is None:
        raise BoardSignerError(f"{problem_id}: needs a verifier command and base commit pin")
    if offered.direction is not problem.direction:
        raise BoardSignerError(f"{problem_id}: wrong metric direction")
    return offered


def _resolve_pins(
    pack: str, rows: Iterable[ArenaRow], problem_pins: Iterable[ProblemPin]
) -> dict[str, ProblemPin]:
    offered: dict[str, ProblemPin] = {}
    for pin in problem_pins:
        if offered.setdefault(pin.problem_id, pin) != pin:
            raise BoardSignerError("conflicting pins for one problem")
    wanted = {row.receipt.problem_id for row in rows}
    resolved = {name: _resolve_pin(pack, name, offered.get(name)) for name in sorted(wanted)}
    if not set(offered) <= wanted:
        raise BoardSignerError("a problem pin matches no receipt")
    return resolved


def _admit_receipt(
    row: ArenaRow, pin: ProblemPin, witness_keys: frozenset[str], captured_at: datetime
) -> VerificationReceipt:
    """Return the publishable receipt, or raise. Never returns a doubtful one."""
    receipt = row.receipt
    # Rows built in code never went through parse_rows, so check every field here too.
    assert_public(
        {"contributor": row.contributor, "receipt": receipt.model_dump(mode="json")}, "receipt"
    )
    if not _CONTRIBUTOR_RE.fullmatch(row.contributor):
        raise BoardSignerError("contributor must be 1-32 ASCII letters, digits or hyphens")
    if not receipt_id_matches_content(receipt):
        raise BoardSignerError("receipt_id does not match the receipt content")
    if receipt.verdict is not Verdict.PASS or receipt.failure_reason is not None:
        raise BoardSignerError("receipt is not a clean pass")
    if (
        receipt.security_acceptance is not True
        or receipt.sandbox_kind is not SandboxKind.OPENSWARM_FIRECRACKER
        or receipt.allow_unsandboxed_reason is not None
    ):
        raise BoardSignerError("receipt has no Firecracker security acceptance")
    # Screening replays are signed too, but with a cheaper command. They must not rank.
    if receipt.command_sha256 != pin.command_sha256:
        raise BoardSignerError("receipt used another verifier command")
    if receipt.replayed_from_base_sha != pin.base_sha:
        raise BoardSignerError("receipt was replayed from another base commit")
    if not verify_receipt_signature(receipt, trusted_pubkeys=witness_keys, require_signed=True):
        raise BoardSignerError("receipt has no valid signature from a pinned Witness key")
    if receipt.metric_value is None or not math.isfinite(receipt.metric_value):
        raise BoardSignerError("receipt metric is not finite")
    if not math.isfinite(receipt.duration_seconds):
        raise BoardSignerError("receipt duration is not finite")
    if receipt.verified_at.utcoffset() is None:
        raise BoardSignerError("receipt verified_at has no timezone")
    if receipt.verified_at > captured_at:
        raise BoardSignerError("receipt is newer than the snapshot")
    # These fields are loosely typed, so free text could reach the public board.
    texts = (
        receipt.attempt_id,
        receipt.environment_digest,
        receipt.replayed_from_base_sha,
        receipt.daemon_id,
        receipt.run_id,
        receipt.request_nonce,
        *(mutant.run_id for mutant in receipt.hostile_attestations or ()),
        *(mutant.request_nonce for mutant in receipt.hostile_attestations or ()),
    )
    if not all(text is not None and _SAFE_TEXT_RE.fullmatch(text) for text in texts):
        raise BoardSignerError("receipt identifier contains unsafe text")
    if not all(_HEX64_RE.fullmatch(d) for d in (receipt.stdout_sha256, receipt.stderr_sha256)):
        raise BoardSignerError("receipt output digest is not a SHA-256")
    if len(receipt.metrics) > _MAX_METRICS or not all(
        _METRIC_KEY_RE.fullmatch(key) for key in receipt.metrics
    ):
        raise BoardSignerError("receipt metric names are unsafe or too many")
    # Host telemetry is unsigned, outside receipt_id, and describes our machines.
    return receipt.model_copy(update={"host_telemetry": None})


def _deduplicate(rows: Iterable[ArenaRow]) -> list[ArenaRow]:
    """Drop exact copies. Refuse everything else the offline verifier calls a duplicate."""
    by_id: dict[str, ArenaRow] = {}
    for row in rows:
        if by_id.setdefault(row.receipt.receipt_id, row) != row:
            raise BoardSignerError("conflicting rows share one receipt_id")
    seen: set[tuple[str, str | None]] = set()
    for row in by_id.values():
        receipt = row.receipt
        # attempt_id is not covered by the Witness signature. Without the run checks one
        # signed replay could be listed several times under different attempts.
        marks = [
            ("attempt", receipt.attempt_id),
            (f"patch for {receipt.problem_id}", receipt.patch_sha256),
        ]
        for run in (receipt, *(receipt.hostile_attestations or ())):
            marks += [
                ("signature", run.signature_hex),
                ("nonce", run.request_nonce),
                ("run", run.run_id),
            ]
        if len(set(marks)) != len(marks) or not seen.isdisjoint(marks):
            raise BoardSignerError("one attempt, patch or Witness replay backs several receipts")
        seen.update(marks)
    return list(by_id.values())


def _build_entries(
    rows: Sequence[ArenaRow],
    *,
    pins: PackPins,
    problem_pins: Iterable[ProblemPin],
    witness_keys: frozenset[str],
    snapshot_time: int,
) -> tuple[ArenaEntry, ...]:
    """Admit every row or raise. The result does not depend on the order of ``rows``."""
    resolved = _resolve_pins(pins.pack_id, rows, problem_pins)
    unique = _deduplicate(rows)
    if len(unique) > MAX_ENTRIES:  # Before the signature checks, which take milliseconds each.
        raise BoardSignerError(f"a board holds at most {MAX_ENTRIES} receipts")
    captured_at = datetime.fromtimestamp(snapshot_time, UTC)
    entries = [
        ArenaEntry(
            track="open_arena",
            pack_id=pins.pack_id,
            pack_sha256=pins.pack_sha256,
            lock_sha256=pins.lock_sha256,
            direction=resolved[row.receipt.problem_id].direction,
            contributor=row.contributor,
            receipt=_admit_receipt(
                row, resolved[row.receipt.problem_id], witness_keys, captured_at
            ),
        )
        for row in unique
    ]
    return tuple(sorted(entries, key=lambda entry: entry.receipt.receipt_id))


# ---------------------------------------------------------------------------
# Signing and offline verification
# ---------------------------------------------------------------------------


def _sized(text: str) -> bytes:
    """``text`` as file bytes ending in a newline, or raise when no reader would accept them."""
    data = text.encode("utf-8")
    if not data.endswith(b"\n"):
        data += b"\n"
    if len(data) > MAX_SNAPSHOT_BYTES:
        raise BoardSignerError(f"snapshot is larger than {MAX_SNAPSHOT_BYTES} bytes")
    return data


def _file_data(snapshot: SignedArenaSnapshot) -> bytes:
    """The exact bytes of a snapshot file, or raise when no reader would accept them."""
    return _sized(canonical_json(snapshot.model_dump(mode="json")))


def sign_snapshot(
    rows: Iterable[ArenaRow],
    *,
    pins: PackPins,
    key: Ed25519KeyPair,
    trusted_witness_pubkeys: Collection[str],
    snapshot_time: int,
    problem_pins: Iterable[ProblemPin] = (),
) -> SignedArenaSnapshot:
    """Admit every row or raise, then sign the snapshot.

    ``problem_pins`` is needed for problems whose verifier command and base commit are
    not fixed in ``PUBLIC_PACKS``.
    """
    offered_rows = list(rows)
    offered_pins = list(problem_pins)
    if not offered_rows:
        raise BoardSignerError("refusing to sign an empty board")
    witness_keys = _witness_keys(trusted_witness_pubkeys)
    try:
        draft = SignedArenaSnapshot(
            version="arena-snapshot-v1",
            snapshot_time=snapshot_time,
            entries=_build_entries(
                offered_rows,
                pins=pins,
                problem_pins=offered_pins,
                witness_keys=witness_keys,
                snapshot_time=snapshot_time,
            ),
            signature_hex="0" * 128,
        )
        _file_data(draft)  # The placeholder is as long as the signature.
        signature = key.sign(signing_bytes(SNAPSHOT_DOMAIN, draft, "signature_hex"))
    except BoardSignerError:
        raise
    except (ValueError, TypeError, OverflowError, OSError):
        raise BoardSignerError("cannot sign board: malformed row or snapshot time") from None
    # Publish only what a reader will accept.
    return check_signed_snapshot(
        draft.model_copy(update={"signature_hex": signature.hex()}),
        public_key_hex=key.public_key_hex,
        trusted_witness_pubkeys=witness_keys,
        expected_pins=pins,
        problem_pins=offered_pins,
    )


def _load_exact(record: SignedArenaSnapshot | Mapping[str, object] | str) -> SignedArenaSnapshot:
    """Parse a snapshot and require that it is already in its one normal form.

    Pydantic and the canonical hash both forgive small edits, such as ``-0.0`` for
    ``0.0`` or another spelling of a timestamp. A signed record must not change at all.
    """
    try:
        if isinstance(record, str):
            source = record
        elif isinstance(record, BaseModel):
            source = canonical_json(record.model_dump(mode="json"))
        else:
            # Compact and unescaped, so the size is that of the file.
            source = json.dumps(
                dict(record), separators=(",", ":"), ensure_ascii=False, allow_nan=False
            )
        _sized(source)  # Refuse oversized input before parsing it.
        raw = loads_strict(source)
        parsed = _parse_model(SignedArenaSnapshot, raw, "snapshot")
        text = json.dumps(
            raw, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
        )
        if text.encode("utf-8") + b"\n" != _file_data(parsed):
            raise BoardSignerError("snapshot is not in normal form")
        return parsed
    except BoardSignerError:
        raise
    except (ValueError, TypeError, AttributeError, OverflowError, RecursionError):
        raise BoardSignerError("malformed snapshot") from None


def check_signed_snapshot(
    snapshot: SignedArenaSnapshot | Mapping[str, object] | str,
    *,
    public_key_hex: str,
    trusted_witness_pubkeys: Collection[str],
    expected_pins: PackPins | None = None,
    problem_pins: Iterable[ProblemPin] = (),
) -> SignedArenaSnapshot:
    """Verify every signature and rebuild the entries from their receipts, or raise.

    ``problem_pins`` is needed for the same problems as in :func:`sign_snapshot`. Pass
    JSON text rather than a parsed mapping to have duplicate keys detected.
    """
    parsed = _load_exact(snapshot)
    if not verify(
        bytes.fromhex(_hex_key(public_key_hex, "board public key")),
        signing_bytes(SNAPSHOT_DOMAIN, parsed, "signature_hex"),
        bytes.fromhex(parsed.signature_hex),
    ):
        raise BoardSignerError("snapshot has no valid signature from the pinned board key")
    first = parsed.entries[0]
    pins = PackPins(
        pack_id=first.pack_id, pack_sha256=first.pack_sha256, lock_sha256=first.lock_sha256
    )
    if expected_pins is not None and pins != expected_pins:
        raise BoardSignerError("snapshot was made for another pack version")
    try:
        expected = _build_entries(
            [ArenaRow(entry.receipt, entry.contributor) for entry in parsed.entries],
            pins=pins,
            problem_pins=problem_pins,
            witness_keys=_witness_keys(trusted_witness_pubkeys),
            snapshot_time=parsed.snapshot_time,
        )
    except BoardSignerError:
        raise
    except (ValueError, TypeError, OverflowError, OSError):
        raise BoardSignerError("malformed receipt") from None
    if parsed.entries != expected:
        raise BoardSignerError("entries differ from those rebuilt from their receipts")
    return parsed


def verify_signed_snapshot(
    snapshot: SignedArenaSnapshot | Mapping[str, object] | str,
    *,
    public_key_hex: str,
    trusted_witness_pubkeys: Collection[str],
    expected_pins: PackPins | None = None,
    problem_pins: Iterable[ProblemPin] = (),
) -> bool:
    """True only when :func:`check_signed_snapshot` accepts the snapshot."""
    try:
        check_signed_snapshot(
            snapshot,
            public_key_hex=public_key_hex,
            trusted_witness_pubkeys=trusted_witness_pubkeys,
            expected_pins=expected_pins,
            problem_pins=problem_pins,
        )
    except BoardSignerError:
        return False
    return True


# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _FileBytes:
    data: bytes
    mode: int
    owner: int

    @classmethod
    def read(cls, path: Path, label: str, max_bytes: int) -> Self:
        """Read a regular file. Errors name ``label``, never the path or the content."""
        try:
            refuse_symlinks_in_path(path.absolute())
        except (ValueError, OSError):
            raise BoardSignerError(f"{label}: symlink or unusable path") from None
        try:
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
        except (OSError, ValueError) as exc:
            code = exc.errno if isinstance(exc, OSError) else None
            reason = "symlink" if code == errno.ELOOP else "cannot open file"
            raise BoardSignerError(f"{label}: {reason}") from None
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode):
                raise BoardSignerError(f"{label}: not a regular file")
            with os.fdopen(fd, "rb", closefd=False) as handle:
                data = handle.read(max_bytes + 1)
        except OSError:
            raise BoardSignerError(f"{label}: cannot read file") from None
        finally:
            os.close(fd)
        if len(data) > max_bytes:
            raise BoardSignerError(f"{label}: larger than {max_bytes} bytes")
        return cls(data, info.st_mode, info.st_uid)


def read_text(path: Path, label: str, *, max_bytes: int) -> str:
    try:
        return _FileBytes.read(path, label, max_bytes).data.decode("utf-8")
    except UnicodeDecodeError:
        raise BoardSignerError(f"{label}: not UTF-8") from None


def load_signing_key(path: Path) -> Ed25519KeyPair:
    """Load a seed stored as 32 raw bytes or 64 hex characters, with mode exactly 0600."""
    file = _FileBytes.read(path, "signing key", _MAX_KEY_BYTES)
    if stat.S_IMODE(file.mode) != 0o600 or file.owner != os.geteuid():
        raise BoardSignerError("signing key: must be owned by this user with mode 0600")
    if len(file.data) == 32:
        return keypair_from_seed(file.data)
    text = file.data.decode("ascii", errors="replace").strip().lower()
    if not _HEX64_RE.fullmatch(text):
        raise BoardSignerError("signing key: expected a 32-byte seed or 64 hex characters")
    return keypair_from_seed(bytes.fromhex(text))


def load_pack_pins(pack_dir: Path) -> PackPins:
    """Hash ``lock.json``, and ``manifest.json`` when the pack has one."""
    root = pack_dir.absolute()
    if root.name not in PUBLIC_PACKS:
        raise BoardSignerError("not a registered public pack")
    digests: dict[str, str | None] = {"manifest.json": None}
    for name in ("lock.json", "manifest.json"):
        path = root / name
        if name == "manifest.json" and not os.path.lexists(path):
            continue
        text = read_text(path, name, max_bytes=MAX_PACK_FILE_BYTES)
        if not isinstance(loads_strict(text), dict):
            raise BoardSignerError(f"{name}: expected a JSON object")
        # Strict UTF-8 decoding is lossless, so this is the digest of the file bytes.
        digests[name] = sha256_text(text)
    lock = digests["lock.json"]
    assert lock is not None
    return PackPins(
        pack_id=root.name, pack_sha256=digests["manifest.json"] or lock, lock_sha256=lock
    )


def write_snapshot(path: Path, snapshot: SignedArenaSnapshot) -> None:
    """Replace ``path`` atomically, without following symlinks."""
    data = _file_data(snapshot)
    target = path.absolute()
    try:
        refuse_symlinks_in_path(target)
        if os.path.lexists(target) and not target.is_file():
            raise ValueError
    except (ValueError, OSError):
        raise BoardSignerError("output: symlink or not a regular file") from None
    staging = f".{secrets.token_hex(8)}.tmp"
    try:
        parent = os.open(target.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC
            fd = os.open(staging, flags, 0o644, dir_fd=parent)
            try:
                with os.fdopen(fd, "wb") as handle:
                    handle.write(data)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(staging, target.name, src_dir_fd=parent, dst_dir_fd=parent)
            except BaseException:
                os.unlink(staging, dir_fd=parent)
                raise
            os.fsync(parent)
        finally:
            os.close(parent)
    except OSError as exc:
        raise BoardSignerError(f"output: {exc.strerror or 'write failed'}") from None
