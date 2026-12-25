"""Offline check of one Arena submission bundle against trusted keys and pins.

Nothing from the bundle is executed, and nothing is submitted. No writer in this repo
produces this layout yet; the bundles of ``run_commit_golf_swarm.py`` have another one. A
bundle holds only these files:

- ``bundle.json``: the submitter's claims (:class:`BundleClaims`).
- ``receipt.json``: one Witness ``VerificationReceipt``, as the ledger stores it.
- ``patch.diff``: the exact bytes the Witness hashed. The MCP server changes CRLF to LF and
  adds a final newline before it hashes, so its submitters must bundle that text.
- ``board.json`` (optional): a signed ``arena-snapshot-v1`` that lists this receipt.

Every trusted value comes from the caller (:class:`Trust`) or from the pack directory in the
caller's checkout, never from the bundle. A claim in the bundle can only cause a refusal.

- ``REFUSED``: at least one check failed.
- ``INCOMPLETE``: nothing failed, but a file or a trusted value is missing.
- ``ADMITTED``: every check passed.

A supplied board must pass the signer's rules as a whole, so a missing pin for another problem
on it is ``REFUSED``, while a missing pin for the submitted problem is ``INCOMPLETE``.

Every value in the receipt and the board must survive parsing unchanged. The one exception is
the receipt's unsigned ``verified_at``: it is compared as an instant, to the microsecond, so any
spelling of the same instant is accepted. Other spellings of one JSON value, such as ``1.50``
for ``1.5``, an escaped letter or different whitespace, say the same thing and are harmless.
So are ``-0.0`` for ``0.0`` and an omitted default in the receipt; the board allows neither.

The receipt rules are those of ``board_signer.sign_snapshot``, which this module calls. The
signer has no evidence floor and never sees the patch, so both are checked here.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import stat
from collections.abc import Generator, Iterable
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Final, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from swarmlab.contracts import EvidenceLevel, VerificationReceipt
from swarmlab.contracts.atomic import atomic_place_new
from swarmlab.contracts.ed25519 import keypair_from_seed
from swarmlab.contracts.models import verify_receipt_signature
from swarmlab.mcp.board_signer import (
    MAX_SNAPSHOT_BYTES,
    PUBLIC_PACKS,
    ArenaEntry,
    ArenaRow,
    BoardSignerError,
    PackPins,
    ProblemPin,
    check_signed_snapshot,
    load_pack_pins,
    loads_strict,
    parse_rows,
    sign_snapshot,
)
from swarmlab.mcp.join_cli import (
    KNOWN_REPO_HELD_OUT_BY_PACK,
    KNOWN_REPO_HELD_OUT_PROBLEM_IDS,
    WITNESS_UNSIGNED_RECEIPT_FIELDS,
)

BUNDLE_SCHEMA: Final = "swarmlab.arena-submission-bundle.v1"
REPORT_SCHEMA: Final = "swarmlab.arena-submission-verdict.v1"
CLAIMS_FILE: Final = "bundle.json"
RECEIPT_FILE: Final = "receipt.json"
PATCH_FILE: Final = "patch.diff"
BOARD_FILE: Final = "board.json"
REPORT_JSON: Final = "arena-submission-verdict.json"
REPORT_MARKDOWN: Final = "arena-submission-verdict.md"

MAX_FILE_BYTES: Final = {
    CLAIMS_FILE: 16 * 1024,
    RECEIPT_FILE: 1024 * 1024,
    PATCH_FILE: 1024 * 1024,
    BOARD_FILE: MAX_SNAPSHOT_BYTES,
}
_MAX_TIME: Final = 253402300799  # The last second that arena-snapshot-v1 can hold.
_HEX64: Final = r"^[0-9a-f]{64}$"
# Signs the in-memory snapshot whose only purpose is to run the signer's admission rules.
# The seed is public and the snapshot is discarded, so the signature is worth nothing.
_SCRATCH_KEY: Final = keypair_from_seed(b"\0" * 32)

type Status = Literal["PASS", "FAIL", "MISSING", "NOT_SUPPLIED"]
type Verdict = Literal["ADMITTED", "REFUSED", "INCOMPLETE"]

CHECKS: Final = (
    "bundle.files",
    "bundle.claims",
    "receipt.format",
    "problem.public",
    "pins.pack",
    "pins.problem",
    "patch.digest",
    "receipt.signer_key",
    "receipt.signature",
    "receipt.admission",
    "evidence.floor",
    "board.entry",
)

NOTES: Final = (
    "Offline check. No code from the bundle ran, no verifier was replayed, and nothing was "
    "submitted.",
    "The Witness signature does not cover evidence_level, so the evidence floor is checked "
    "against an unsigned field. signed_support says what the signed fields alone support: "
    "verified_oracle needs a signed pass, signed security acceptance and a signed rejection "
    "of every hostile mutant that the Witness committed to.",
    "Hostile mutants are known only by command digest and are not pinned here. That they were "
    "meaningful rests on the Witness.",
    "These receipt fields are not signed by the Witness: "
    + ", ".join(WITNESS_UNSIGNED_RECEIPT_FIELDS)
    + ".",
    "verified_at is compared as an instant, to the microsecond, so a receipt may spell it in "
    "another way than the board does.",
    "Under trusted, matched means that an accepted receipt used the pin. unconfirmed means that "
    "the pin was only given or looked up.",
    "No Witness signature covers the contributor, or the pack and lock digests. Only a board "
    "key vouches for the contributor.",
    "The patch was compared by digest only. Its content and scope were not inspected.",
    "A copied bundle gets the same verdict, and an old genuine board still verifies. Compare "
    "receipt_id and snapshot_time with your own records.",
)


class BundleInputError(ValueError):
    """The caller's own arguments, checkout or paths are unusable. Never quotes them."""


class BundleClaims(BaseModel):
    """What the submitter says. Each value is compared, and none of them is trusted."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    schema_version: Literal["swarmlab.arena-submission-bundle.v1"]
    pack_id: str = Field(min_length=1, max_length=128)
    problem_id: str = Field(min_length=1, max_length=128)
    contributor: str = Field(min_length=1, max_length=128)
    patch_sha256: str = Field(pattern=_HEX64)
    pack_sha256: str = Field(pattern=_HEX64)
    lock_sha256: str = Field(pattern=_HEX64)
    command_sha256: str = Field(pattern=_HEX64)
    base_sha: str = Field(pattern=r"^[0-9a-f]{7,64}$")
    witness_public_key: str | None = Field(default=None, pattern=_HEX64)


@dataclass(frozen=True)
class Trust:
    """Everything the verdict relies on. The caller must obtain it outside the bundle.

    ``problem_pins`` must all name the submitted problem. ``board_problem_pins`` are for
    other problems on the same board. A ``board_public_key`` makes ``board.json`` mandatory.
    ``as_of`` is in Unix seconds: a receipt or board from after that time is refused.
    """

    problems_dir: Path
    as_of: int
    witness_public_keys: tuple[str, ...] = ()
    problem_pins: tuple[ProblemPin, ...] = ()
    board_public_key: str | None = None
    board_problem_pins: tuple[ProblemPin, ...] = ()
    min_evidence_level: EvidenceLevel = EvidenceLevel.VERIFIED_ORACLE

    def __post_init__(self) -> None:
        if type(self.as_of) is not int or not 0 <= self.as_of <= _MAX_TIME:
            raise BundleInputError("the as-of time is out of range")
        keys = [*self.witness_public_keys]
        if self.board_public_key is not None:
            keys.append(self.board_public_key)
        if not all(re.fullmatch(r"[0-9a-f]{64}", key, re.ASCII) for key in keys):
            raise BundleInputError("a trusted public key is not 64 lowercase hex characters")
        if type(self.min_evidence_level) is not EvidenceLevel:
            raise BundleInputError("the evidence floor is not an evidence level")


@dataclass(frozen=True)
class Check:
    status: Status
    detail: str


def _unchecked() -> dict[str, Check]:
    return {
        name: Check("MISSING", "not checked: an input it needs is missing or was refused")
        for name in CHECKS
    }


@dataclass
class Report:
    """``facts`` holds only validated values, so it is safe to print."""

    trusted: dict[str, object]
    checks: dict[str, Check] = field(default_factory=_unchecked)
    facts: dict[str, object] = field(default_factory=dict[str, object])

    def set(self, name: str, status: Status, detail: str) -> None:
        self.checks[name] = Check(status, detail)

    def rule(self, name: str, ok: bool, good: str, bad: str) -> None:
        self.set(name, "PASS" if ok else "FAIL", good if ok else bad)

    @property
    def verdict(self) -> Verdict:
        statuses = {name: check.status for name, check in self.checks.items()}
        if "FAIL" in statuses.values():
            return "REFUSED"
        board = statuses.pop("board.entry", None)
        complete = set(statuses) == set(CHECKS) - {"board.entry"}
        if (
            complete
            and all(status == "PASS" for status in statuses.values())
            and board in ("PASS", "NOT_SUPPLIED")
        ):
            return "ADMITTED"
        return "INCOMPLETE"


# ---------------------------------------------------------------------------
# Bundle files
# ---------------------------------------------------------------------------


@contextmanager
def _directory(path: Path) -> Generator[int]:
    """Open a directory without following a symlink in any component."""
    if ".." in path.parts:
        raise BundleInputError("a directory path contains '..'")
    absolute = path.absolute()
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
    fd = os.open(absolute.anchor, flags)
    try:
        for part in absolute.parts[1:]:
            child = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = child
        yield fd
    finally:
        os.close(fd)


def _read(directory: int, name: str) -> bytes:
    """Read one bounded regular file. Raises ``FileNotFoundError`` only when it is absent."""
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
    fd = os.open(name, flags, dir_fd=directory)
    with os.fdopen(fd, "rb") as handle:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError("not a regular file")
        data = handle.read(MAX_FILE_BYTES[name] + 1)
    if len(data) > MAX_FILE_BYTES[name]:
        raise ValueError("too large")
    return data


def _load(bundle: Path, report: Report) -> dict[str, bytes]:
    files: dict[str, bytes] = {}
    absent: list[str] = []
    try:
        with _directory(bundle) as directory:
            with os.scandir(directory) as entries:
                unknown = any(entry.name not in MAX_FILE_BYTES for entry in entries)
            for name in MAX_FILE_BYTES:
                try:
                    files[name] = _read(directory, name)
                except FileNotFoundError:
                    absent.append(name)
                except (OSError, ValueError):
                    report.set(
                        "bundle.files", "FAIL", f"{name} is not a readable regular file in bounds"
                    )
                    return files
    except OSError:
        raise BundleInputError("the bundle is not a directory that can be opened") from None
    required = [name for name in absent if name != BOARD_FILE]
    if unknown:
        report.set("bundle.files", "FAIL", "the bundle holds a file that is not in its format")
    elif required:
        report.set("bundle.files", "MISSING", f"not in the bundle: {', '.join(required)}")
    else:
        report.set("bundle.files", "PASS", "all required files are present and regular")
    return files


def _parse_claims(data: bytes, report: Report) -> BundleClaims | None:
    try:
        claims = BundleClaims.model_validate(loads_strict(data.decode("utf-8")))
    except (BoardSignerError, UnicodeDecodeError, ValidationError):
        report.set("bundle.claims", "FAIL", f"{CLAIMS_FILE} does not match its schema")
        return None
    report.set("bundle.claims", "PASS", f"{CLAIMS_FILE} matches its schema")
    return claims


def _keeps_values(raw: object, parsed: object) -> bool:
    """Whether every value written in ``raw`` is still the same value in ``parsed``.

    Signatures and comparisons see only parsed values. The models read 2**53 + 1 as the float
    2**53, for example, so without this check a file could show a number that nobody signed.
    """
    if isinstance(raw, dict):
        fields = cast("dict[str, object]", raw)
        kept = cast("dict[str, object]", parsed) if isinstance(parsed, dict) else {}
        return all(_keeps_values(value, kept.get(key)) for key, value in fields.items())
    if isinstance(raw, list):
        items = cast("list[object]", raw)
        others = cast("list[object]", parsed) if isinstance(parsed, list) else []
        return len(items) == len(others) and all(map(_keeps_values, items, others))
    if isinstance(raw, bool) or not isinstance(raw, int | Decimal):
        return type(raw) is type(parsed) and raw == parsed
    if isinstance(parsed, bool) or not isinstance(parsed, int | float):
        return False
    if isinstance(raw, int):
        return raw == parsed
    # Either the shortest decimal for this float, as our writers print it, or its exact value.
    return raw in (Decimal(repr(parsed)), Decimal(parsed))


def _is_exact(text: str, record: BaseModel, *, free: str | None = None) -> bool:
    """Whether ``record`` holds what ``text`` says. ``free`` names one top-level exception."""
    try:
        raw = cast("dict[str, object]", json.loads(text, parse_float=Decimal))
        if free is not None:
            raw.pop(free, None)
        return _keeps_values(raw, record.model_dump(mode="json"))
    except (ValueError, ArithmeticError, RecursionError):
        return False  # Decimal refuses some exponents that a float accepts.


def _parse_receipt(data: bytes, report: Report) -> VerificationReceipt | None:
    """Parse with the signer's strict JSON, public-label firewall and receipt model."""
    try:
        text = data.decode("utf-8")
        # The handle is a placeholder. The claimed one is checked during admission.
        row = {"receipt": loads_strict(text), "contributor": "bundle"}
        receipt = parse_rows(json.dumps(row), problem_pack="")[0].receipt
    except BoardSignerError as exc:
        report.set("receipt.format", "FAIL", str(exc))
        return None
    except (ValueError, RecursionError):
        report.set("receipt.format", "FAIL", f"{RECEIPT_FILE} is not usable JSON")
        return None
    if not _is_exact(text, receipt, free="verified_at"):
        report.set("receipt.format", "FAIL", "a value in the receipt changes when it is parsed")
        return None
    report.set(
        "receipt.format", "PASS", f"{RECEIPT_FILE} has the receipt format and no restricted label"
    )
    return receipt


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------


def _check_problem(
    claims: BundleClaims, receipt: VerificationReceipt | None, report: Report
) -> bool:
    """Exact membership in the signer's allowlist, and not on the join CLI's held-out list.

    Other spellings of a public or held-out ID are not in the allowlist and are refused.
    """
    pack = claims.pack_id
    ids = {claims.problem_id} | ({receipt.problem_id} if receipt else set[str]())
    held_out = KNOWN_REPO_HELD_OUT_BY_PACK.get(pack, frozenset[str]())
    if pack not in PUBLIC_PACKS:
        report.set("problem.public", "FAIL", "the claimed pack is not a public pack")
    elif any(
        name in KNOWN_REPO_HELD_OUT_PROBLEM_IDS or name.removeprefix(f"{pack}:") in held_out
        for name in ids
    ):
        report.set("problem.public", "FAIL", "a held-out problem cannot be submitted")
    elif not all(name in PUBLIC_PACKS[pack] for name in ids):
        report.set("problem.public", "FAIL", "not a public problem of the claimed pack")
    elif len(ids) != 1:
        report.set("problem.public", "FAIL", "the claims and the receipt name different problems")
    else:
        report.facts.update(pack_id=pack, problem_id=claims.problem_id)
        if receipt is not None:
            report.set("problem.public", "PASS", "public problem of a public pack")
        return True
    return False


def _check_pack_pins(claims: BundleClaims, trust: Trust, report: Report) -> PackPins:
    try:
        pins = load_pack_pins(trust.problems_dir / claims.pack_id)
    except BoardSignerError:
        raise BundleInputError("the pack in the trusted checkout cannot be read") from None
    report.trusted["pack_pins"] = {
        "source": "checkout",
        "pack_sha256": pins.pack_sha256,
        "lock_sha256": pins.lock_sha256,
    }
    report.rule(
        "pins.pack",
        (claims.pack_sha256, claims.lock_sha256) == (pins.pack_sha256, pins.lock_sha256),
        "claimed pack and lock digests equal those of the checkout",
        "claimed pack or lock digest differs from the checkout",
    )
    return pins


def _pin_rows(
    offered: Iterable[ProblemPin], pack: str, named: Iterable[str], *, matched: bool
) -> list[dict[str, str]]:
    """List caller pins, and registry pins of the ``named`` problems, for the report.

    IDs are printed only when they are public, so text from a caller or a board never is.
    ``unconfirmed`` means that no accepted receipt was shown to use the pin.
    """
    public = {name for problems in PUBLIC_PACKS.values() for name in problems}
    rows = {
        (pin.problem_id, "argument", pin.command_sha256, pin.base_sha)
        for pin in offered
        if pin.problem_id in public
    }
    for name in named:
        known = PUBLIC_PACKS[pack].get(name)
        if known and known.command_sha256 is not None and known.base_sha is not None:
            rows.add((name, "registry", known.command_sha256, known.base_sha))
    return [
        {
            "problem_id": name,
            "source": source,
            "command_sha256": command,
            "base_sha": base,
            "status": "matched" if matched else "unconfirmed",
        }
        for name, source, command, base in sorted(rows)
    ]


def _check_problem_pin(claims: BundleClaims, trust: Trust, report: Report) -> bool:
    """Compare the claims with the trusted pin. Admission compares the receipt with it."""
    known = PUBLIC_PACKS[claims.pack_id][claims.problem_id]
    if known.command_sha256 is not None and known.base_sha is not None:
        pinned = (known.command_sha256, known.base_sha)
    elif trust.problem_pins:
        offered = [pin for pin in trust.problem_pins if pin.problem_id == claims.problem_id]
        if not offered:
            report.set("pins.problem", "FAIL", "the trusted pin is for another problem")
            return False
        pinned = (offered[0].command_sha256, offered[0].base_sha)
    else:
        report.set("pins.problem", "MISSING", "no trusted verifier command and base commit pin")
        return False
    report.rule(
        "pins.problem",
        (claims.command_sha256, claims.base_sha) == pinned,
        "claimed command digest and base commit equal the trusted pin",
        "claimed command digest or base commit differs from the trusted pin",
    )
    return True


def _check_patch(
    patch: bytes, claims: BundleClaims, receipt: VerificationReceipt, report: Report
) -> None:
    digest = hashlib.sha256(patch).hexdigest()
    report.facts["patch_sha256"] = digest
    if not patch.strip():
        report.set("patch.digest", "FAIL", "the patch has no content")
        return
    report.rule(
        "patch.digest",
        digest == receipt.patch_sha256 == claims.patch_sha256,
        "patch bytes match the digest in the receipt and the claims",
        "patch bytes do not match the digest in the receipt and the claims",
    )


def _check_signature(
    claims: BundleClaims, receipt: VerificationReceipt, trust: Trust, report: Report
) -> None:
    own_key = receipt.signer_pubkey_hex
    keys = trust.witness_public_keys
    if own_key is None:
        report.set("receipt.signer_key", "FAIL", "the receipt is unsigned")
    elif claims.witness_public_key not in (None, own_key):
        report.set("receipt.signer_key", "FAIL", "the claims and the receipt name different keys")
    elif not keys:
        report.set("receipt.signer_key", "MISSING", "no trusted Witness key was given")
    else:
        report.rule(
            "receipt.signer_key",
            own_key in keys,
            "the receipt names a trusted Witness public key",
            "the receipt names a public key that is not trusted",
        )
    # Without a trusted key this only shows whether the receipt is intact, so it cannot pass.
    if not verify_receipt_signature(receipt, trusted_pubkeys=keys or None, require_signed=False):
        report.set(
            "receipt.signature",
            "FAIL",
            "the signature, its key or the signed mutant rejections are not valid and trusted",
        )
    elif not keys:
        report.set(
            "receipt.signature",
            "MISSING",
            "valid only under the receipt's own key: no trusted Witness key was given",
        )
    else:
        report.set("receipt.signature", "PASS", "valid signature from a trusted Witness key")


def _check_admission(
    claims: BundleClaims,
    receipt: VerificationReceipt,
    pins: PackPins,
    trust: Trust,
    report: Report,
    *,
    pinned: bool,
) -> ArenaEntry | None:
    """Run the board signer's own rules on this one receipt.

    A missing key or pin is replaced by the receipt's own value. That can still show a
    refusal, but then the check never passes.
    """
    keys = trust.witness_public_keys or (receipt.signer_pubkey_hex or "",)
    problem_pins = trust.problem_pins
    try:
        if not pinned and not problem_pins:
            problem_pins = (
                ProblemPin(
                    problem_id=receipt.problem_id,
                    direction=PUBLIC_PACKS[claims.pack_id][receipt.problem_id].direction,
                    command_sha256=receipt.command_sha256 or "",
                    base_sha=receipt.replayed_from_base_sha,
                ),
            )
        snapshot = sign_snapshot(
            [ArenaRow(receipt, claims.contributor)],
            pins=pins,
            key=_SCRATCH_KEY,
            trusted_witness_pubkeys=keys,
            snapshot_time=trust.as_of,
            problem_pins=problem_pins,
        )
    except BoardSignerError as exc:
        report.set("receipt.admission", "FAIL", str(exc))
        return None
    except ValidationError:
        report.set("receipt.admission", "FAIL", "the receipt has no usable command or base commit")
        return None
    if not trust.witness_public_keys or not pinned:
        report.set(
            "receipt.admission",
            "MISSING",
            "undecided: a trusted Witness key or problem pin is missing",
        )
        return None
    report.set("receipt.admission", "PASS", "the board signer's rules accept this receipt")
    return snapshot.entries[0]


def _other_problems(text: str, own: str) -> set[str]:
    """Every other problem ID on a board that may be malformed. Unchecked: do not print."""
    try:
        raw = json.loads(text)
    except (ValueError, RecursionError):
        return set()
    found: set[str] = set()
    entries = cast("dict[str, object]", raw).get("entries") if isinstance(raw, dict) else None
    for entry in cast("list[object]", entries) if isinstance(entries, list) else []:
        receipt = cast("dict[str, object]", entry).get("receipt") if isinstance(entry, dict) else 0
        name = (
            cast("dict[str, object]", receipt).get("problem_id") if isinstance(receipt, dict) else 0
        )
        if isinstance(name, str) and name != own:
            found.add(name)
    return found


def _check_board(
    data: bytes | None, entry: ArenaEntry | None, pins: PackPins, trust: Trust, report: Report
) -> None:
    if data is None:
        if trust.board_public_key is None:
            report.set("board.entry", "NOT_SUPPLIED", "no board and no board key were given")
        else:
            report.set("board.entry", "MISSING", f"a board key was given, but no {BOARD_FILE}")
        return
    if trust.board_public_key is None:
        report.set("board.entry", "MISSING", "no trusted board key was given")
        return
    if entry is None:
        report.set("board.entry", "MISSING", "undecided: receipt.admission did not pass")
        return
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        report.set("board.entry", "FAIL", f"{BOARD_FILE} is not UTF-8")
        return
    pack, own_id = entry.pack_id, entry.receipt.problem_id
    offered, others = trust.board_problem_pins, _other_problems(text, own_id)
    # Recorded before the check, so that a refusal also shows the pins it may rest on.
    report.trusted["board_problem_pins"] = _pin_rows(offered, pack, others, matched=False)
    try:
        # The signer refuses pins that no receipt needs, so pass this one only when it is used.
        own = trust.problem_pins if PUBLIC_PACKS[pack][own_id].command_sha256 is None else ()
        board = check_signed_snapshot(
            text,
            public_key_hex=trust.board_public_key,
            trusted_witness_pubkeys=trust.witness_public_keys,
            expected_pins=pins,
            problem_pins=(*own, *offered),
        )
    except BoardSignerError as exc:
        report.set("board.entry", "FAIL", str(exc))
        return
    # The signer accepted every row and refuses unused pins, so each pin matched a receipt.
    report.trusted["board_problem_pins"] = _pin_rows(offered, pack, others, matched=True)
    if not _is_exact(text, board):
        report.set("board.entry", "FAIL", "a value on the board changes when it is parsed")
        return
    report.facts["board_snapshot_time"] = board.snapshot_time
    report.facts["board_age_seconds"] = trust.as_of - board.snapshot_time
    if board.snapshot_time > trust.as_of:
        report.set("board.entry", "FAIL", "the board is newer than the as-of time")
        return
    # Equality covers the contributor, pins, direction and every published receipt field.
    report.rule(
        "board.entry",
        entry in board.entries,
        "the signed board lists this receipt, as published, under the claimed contributor",
        "the signed board has no entry equal to this submission",
    )


def _record_entry(entry: ArenaEntry, trust: Trust, report: Report) -> None:
    """Record facts of an admitted receipt, and what its signed fields say about evidence."""
    receipt = entry.receipt
    # The contract demands the full signed proof for this level, whatever the receipt claims.
    as_oracle = receipt.model_copy(update={"evidence_level": EvidenceLevel.VERIFIED_ORACLE})
    proven = verify_receipt_signature(
        as_oracle, trusted_pubkeys=trust.witness_public_keys, require_signed=True
    )
    support = EvidenceLevel.VERIFIED_ORACLE if proven else EvidenceLevel.LIMITED
    report.facts.update(
        contributor=entry.contributor,
        direction=entry.direction.value,
        receipt_id=receipt.receipt_id,
        metric_value=receipt.metric_value,
        signer_public_key=receipt.signer_pubkey_hex,
        verified_at_unsigned=receipt.verified_at.isoformat(),
        evidence_level_unsigned=receipt.evidence_level.name.lower(),
        signed_support=support.name.lower(),
    )


def _describe(trust: Trust) -> dict[str, object]:
    keys = sorted(set(trust.witness_public_keys))
    board = trust.board_public_key
    return {
        "as_of": {"source": "argument", "value": trust.as_of},
        "witness_public_keys": {"source": "argument" if keys else "none", "values": keys},
        "board_public_key": {"source": "none" if board is None else "argument", "value": board},
        "min_evidence_level": {
            "source": "argument or default",
            "value": trust.min_evidence_level.name.lower(),
            "below_default": trust.min_evidence_level < EvidenceLevel.VERIFIED_ORACLE,
        },
        "pack_pins": {"source": "none"},
        "problem_pins": [],
        "board_problem_pins": [],
    }


def require_outside(bundle: Path, path: Path, label: str) -> None:
    """Refuse a trusted input or an output location inside the bundle."""
    try:
        inside = path.resolve().is_relative_to(bundle.resolve())
    except (OSError, RuntimeError):
        raise BundleInputError(f"{label} cannot be resolved") from None
    if inside:
        raise BundleInputError(f"{label} must not be inside the bundle")


def verify_bundle(bundle: Path, trust: Trust) -> Report:
    """Check one bundle directory. Raises only when the caller's own inputs are unusable."""
    require_outside(bundle, trust.problems_dir, "the problems directory")
    report = Report(trusted=_describe(trust))
    files = _load(bundle, report)
    receipt_data, patch = files.get(RECEIPT_FILE), files.get(PATCH_FILE)
    receipt = None if receipt_data is None else _parse_receipt(receipt_data, report)
    claims_data = files.get(CLAIMS_FILE)
    claims = None if claims_data is None else _parse_claims(claims_data, report)
    if receipt is not None:
        report.rule(
            "evidence.floor",
            receipt.evidence_level >= trust.min_evidence_level,
            "the claimed level meets the floor, but this field is not signed",
            "the claimed evidence level is below the floor",
        )
    if claims is None:
        return report
    if receipt is not None:
        _check_signature(claims, receipt, trust, report)
        if patch is not None:
            _check_patch(patch, claims, receipt, report)
    if not _check_problem(claims, receipt, report):
        return report
    pins = _check_pack_pins(claims, trust, report)
    pinned = _check_problem_pin(claims, trust, report)
    names = [claims.problem_id]
    report.trusted["problem_pins"] = _pin_rows(
        trust.problem_pins, claims.pack_id, names, matched=False
    )
    entry = None
    if receipt is not None:
        entry = _check_admission(claims, receipt, pins, trust, report, pinned=pinned)
    if entry is not None:
        report.trusted["problem_pins"] = _pin_rows(
            trust.problem_pins, claims.pack_id, names, matched=True
        )
        _record_entry(entry, trust, report)
    _check_board(files.get(BOARD_FILE), entry, pins, trust, report)
    return report


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------


def render_markdown(report: Report) -> str:
    lines = [
        "# Arena submission verdict",
        "",
        f"Verdict: **{report.verdict}**",
        "",
        f"This page counts only together with `{REPORT_JSON}`, whose `markdown_sha256` must be "
        "the SHA-256 of this file.",
        "",
        "| Check | Status | Detail |",
        "| --- | --- | --- |",
    ]
    lines += [
        f"| `{name}` | {check.status} | {check.detail} |" for name, check in report.checks.items()
    ]
    for title, values in (("Trusted input", report.trusted), ("Fact", report.facts)):
        lines += ["", f"| {title} | Value |", "| --- | --- |"]
        lines += [
            f"| `{name}` | `{json.dumps(values[name], sort_keys=True)}` |"
            for name in sorted(values)
        ]
    lines += ["", "## Limits", "", *(f"- {note}" for note in NOTES)]
    return "\n".join(lines) + "\n"


def render_json(report: Report) -> str:
    payload = {
        "schema_version": REPORT_SCHEMA,
        "verdict": report.verdict,
        "checks": [
            {"id": name, "status": check.status, "detail": check.detail}
            for name, check in report.checks.items()
        ],
        "trusted": report.trusted,
        "facts": report.facts,
        "notes": NOTES,
        "markdown_sha256": hashlib.sha256(render_markdown(report).encode("utf-8")).hexdigest(),
    }
    return json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"


_FOLDER_FLAGS: Final = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC


def _stage(parent: int, staging: str, documents: dict[str, bytes]) -> None:
    """Write every document to a new private directory and flush it to disk."""
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC
    os.mkdir(staging, 0o700, dir_fd=parent)
    folder = os.open(staging, _FOLDER_FLAGS, dir_fd=parent)
    try:
        for name, data in documents.items():
            with os.fdopen(os.open(name, flags, 0o644, dir_fd=folder), "wb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
        os.fsync(folder)
    finally:
        os.close(folder)


def _discard(parent: int, staging: str, names: Iterable[str]) -> None:
    """Remove a staging directory. Does nothing once it has been renamed to the output."""
    with suppress(OSError):
        folder = os.open(staging, _FOLDER_FLAGS, dir_fd=parent)
        try:
            for name in names:
                with suppress(FileNotFoundError):
                    os.unlink(name, dir_fd=folder)
        finally:
            os.close(folder)
        os.rmdir(staging, dir_fd=parent)


def publish(report: Report, output: Path) -> None:
    """Publish both documents as the new directory ``output``, in one exclusive rename.

    ``output`` never exists with only one document in it. A failure before the rename leaves no
    ``output``; a killed process can leave only a hidden private staging directory next to it,
    which does not block a retry. The new directory has mode 0700.
    """
    documents = {
        REPORT_MARKDOWN: render_markdown(report).encode("utf-8"),
        REPORT_JSON: render_json(report).encode("utf-8"),
    }
    full = output.absolute()
    if full.name in ("", "..") or "\0" in full.name:
        raise BundleInputError("the output directory has no usable name")
    staging = f".arena-submission-verdict.{secrets.token_hex(16)}"
    try:
        with _directory(full.parent) as parent:
            try:
                _stage(parent, staging, documents)
                # Naming the parent by its open handle keeps a swapped path out of the rename.
                handle = Path(f"/proc/self/fd/{parent}")
                base = handle if handle.is_dir() else full.parent
                atomic_place_new(base / staging, base / full.name)
            except BaseException:
                _discard(parent, staging, documents)
                raise
            try:
                os.fsync(parent)
            except OSError:
                raise BundleInputError(
                    "the verdict was published, but may not survive a system crash"
                ) from None
    except FileExistsError:
        raise BundleInputError("the output directory already exists") from None
    except OSError:
        raise BundleInputError("the verdict could not be written") from None
