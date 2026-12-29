"""Offline check that signed Witness receipts from independent hosts form a quorum.

Inputs:

- Registry, the trust root: a JSON object that maps each ``daemon_id`` to ``pubkey_hex``,
  ``host_id``, ``rootfs_sha256`` and ``active``. Nothing in this repo writes it yet. A daemon
  takes a new ``daemon_id`` at every start, so an entry covers one process. A restarted Witness
  that keeps its key needs its entry replaced, because one key may appear only once.
  If operator_id is supplied it must cover every host consistently. Without it the registry
  owner asserts independent operation of each distinct host.
- Bundle: a directory of ``*.json`` receipts, as ``LedgerStore.save_receipt`` writes them, or a
  JSONL file with one receipt per line, which nothing in this repo writes yet. The SQLite ledger
  is not read. Any other directory entry is an error, because it could be a rejection.

A full acceptance is a PASS with ``security_acceptance``, ``VERIFIED_ORACLE``, a fitting
``receipt_id``, a valid signature, and a run ID and nonce that no other receipt uses. If it comes
from a daemon that is not listed or not active, it is excluded: listed in the report, but never a
vote and never compared with other receipts. Every other receipt belongs to the group of its
``attempt_id``. Votes are never pooled across groups. The rules for one group, in this order:

1. ``QUORUM_REFUSED`` if any receipt in it is not a full acceptance, whoever sent it, or is signed
   with another key than the registry lists, or if its receipts disagree on what was tested.
2. ``QUORUM_REFUSED`` if another group with the same problem and patch is refused by rule 1 or has
   no quorum of its own. ``attempt_id`` is not signed, so an edit could have moved a rejection or
   a contradicting receipt there. So an incomplete attempt also refuses a complete one, even if
   both are honest. Two attempts that each reach a quorum do not affect each other.
3. ``QUORUM_INCOMPLETE`` if fewer than ``min_quorum`` independently operated hosts accepted.
4. ``QUORUM_VERIFIED`` otherwise.

A receipt that cannot be authenticated may be an altered rejection of any attempt, so it refuses
every group.

A receipt states no host and no rootfs. Both come from the registry alone. The signed
``environment_digest`` is opaque here: each backend hashes its own list of inputs, so no rootfs
digest can be derived from it. It is only compared between receipts.

The Markdown is written first and the JSON last. A report counts only if both files exist and
``markdown_sha256`` in the JSON matches. A failed run may leave the Markdown alone. It is never
removed or replaced here. Files are linked from an unnamed temporary file, so publication needs
Linux, a file system with ``O_TMPFILE`` and a usable ``/proc/self/fd``. Otherwise it fails.
"""

from __future__ import annotations

import errno
import hashlib
import ipaddress
import json
import math
import os
import re
import stat
import sys
from collections import Counter, defaultdict
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager, suppress
from dataclasses import asdict, dataclass, replace
from decimal import Decimal
from fractions import Fraction
from itertools import islice
from pathlib import Path
from statistics import median
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from swarmlab.adapters.eval_client import unique_json_object
from swarmlab.cluster.replay_drift_audit import MAX_BATCH_BYTES, MAX_BYTES, MAX_RECEIPTS
from swarmlab.contracts.hashing import canonical_sha256, sha256_text
from swarmlab.contracts.ledger import receipt_id_matches_content
from swarmlab.contracts.models import (
    EvidenceLevel,
    Verdict,
    VerificationReceipt,
    normalize_host_name,
    verify_receipt_signature,
)
from swarmlab.core import multi_host_witness_quorum as policy
from swarmlab.telemetry.limits import bounded, directory_fd

REPORT_SCHEMA = "swarmlab.witness-quorum-audit/v1"
REPORT_JSON = "witness-quorum-audit.json"
REPORT_MARKDOWN = "witness-quorum-audit.md"

MAX_REGISTRY_BYTES = 1 << 20
MAX_WITNESSES = 1024
# Each check takes milliseconds in pure Python, and one receipt can hold hundreds of mutants.
MAX_SIGNATURES = 8192

type QuorumVerdict = Literal["QUORUM_VERIFIED", "QUORUM_INCOMPLETE", "QUORUM_REFUSED"]

# Shown next to every QUORUM_VERIFIED.
VERIFIED_CAVEATS = (
    "This covers only the receipts supplied. A rejecting receipt that was left out cannot be "
    "detected.",
    "attempt_id and evidence_level are not signed. The signatures cover the problem, base, patch "
    "and command, so the link to this attempt and the VERIFIED_ORACLE label rest on the bundle.",
    "Hosts, operators, rootfs digests and active flags come only from the registry. "
    "Independent operation per host is assumed if operator IDs are absent.",
)

# The receipt fields that the rules read. Every other signed field only has to match the
# signature, and every other unsigned field only has to match the receipt_id, if that covers it.
SIGNED_FIELDS_USED = (
    "command_sha256",
    "daemon_id",
    "environment_digest",
    "hostile_attestations",
    "hostile_set_sha256",
    "patch_sha256",
    "problem_id",
    "replayed_from_base_sha",
    "request_nonce",
    "run_id",
    "security_acceptance",
)
SIGNED_AS_OUTCOME_ONLY = ("verdict",)
SIGNED_FIELDS_REPORTED_ONLY = ("metric_value", "timing_samples_s")
UNSIGNED_FIELDS_USED = ("attempt_id", "evidence_level", "receipt_id")
REGISTRY_ONLY_FACTS = ("active", "host_id", "operator_id", "pubkey_hex", "rootfs_sha256")

NOTES = (
    "Votes count distinct operators, using host IDs if the registry omits operator IDs.",
    "Votes count per attempt_id and are never pooled.",
    "Excluded receipts form no group. An attempt with only such receipts gets no verdict here.",
    "The signature covers the outcome pass, fail or timeout, not the exact verdict label. fail and "
    "rejected_vacuous sign the same outcome. error and rejected_hostile are never signed.",
    "The environment digest is opaque. Its inputs depend on the backend.",
    "The quorum is about the PASS verdict. Scores are not compared as a condition.",
    "Timing never changes the verdict.",
    "The command, base and hostile mutants are compared between receipts, not with a problem "
    "definition.",
    "The registry owner vouches that different host_id values are different machines.",
)

EXPLANATIONS = {
    # Refusals
    "VERDICT_NOT_PASS": "A receipt reports a rejection, error or timeout.",
    "NOT_SECURITY_ACCEPTED": "A receipt does not have security_acceptance.",
    "EVIDENCE_BELOW_VERIFIED_ORACLE": "A receipt claims less than VERIFIED_ORACLE.",
    "UNSIGNED": "A receipt has no signature.",
    "SIGNATURE_INVALID": "A signature or signed hostile proof does not match the receipt.",
    "KEY_MISMATCH": "A receipt names a listed daemon but is signed with another key.",
    "RECEIPT_ID_MISMATCH": "A receipt_id does not match the receipt content.",
    "REQUEST_NONCE_REUSED": "Two different receipts share a request nonce.",
    "RUN_ID_REUSED": "Two different receipts share a run ID.",
    "SAME_PATCH_UNRESOLVED": "Another attempt with the same problem and patch is refused or has no "
    "quorum of its own. attempt_id is not signed, so its receipts could belong to this attempt.",
    "PROBLEM_MISMATCH": "Receipts for one attempt name different problems.",
    "BASE_MISMATCH": "Receipts name different base commits.",
    "PATCH_MISMATCH": "Receipts for one attempt name different patches.",
    "COMMAND_MISMATCH": "Receipts name different verifier commands.",
    "ENVIRONMENT_MISMATCH": "Receipts have different environment digests.",
    "HOSTILE_SET_MISMATCH": "Receipts commit to different hostile mutants.",
    "ROOTFS_MISMATCH": "The registry lists different rootfs digests for the accepting Witnesses.",
    "UNAUTHENTICATED_RECEIPT_IN_BUNDLE": "The bundle has a receipt that cannot be authenticated. "
    "It could be an altered rejection of this attempt.",
    # Missing evidence
    "NOT_ENOUGH_HOSTS": "Fewer independently operated hosts accepted than the quorum needs.",
    # Remarks, which never change the verdict
    "SAME_PATCH_IN_OTHER_ATTEMPT": "Another attempt has the same problem and patch. Its votes are "
    "not counted here, and its receipts are not compared with these.",
    "DAEMON_NOT_LISTED": "Not a vote: the daemon is not in the registry. A daemon_id changes at "
    "every restart, so the receipt can come from an earlier process.",
    "WITNESS_INACTIVE": "Not a vote: the registry marks this Witness as inactive.",
    "HOST_COUNTED_ONCE": "Several accepting receipts come from one host and count as one vote.",
    "OPERATOR_COUNTED_ONCE": "Several accepting hosts share an operator and count as one vote.",
    "SCORES_DIFFER": "Accepting Witnesses signed different scores.",
    "TIMING_SPREAD_EXCEEDED": "Median times differ between hosts by more than the limit.",
    "TIMING_INCOMPLETE": "Not every accepting host signed timing samples, or only one host did.",
}

_PEER_FIELDS = (
    ("PROBLEM_MISMATCH", "problem_id"),
    ("BASE_MISMATCH", "replayed_from_base_sha"),
    ("PATCH_MISMATCH", "patch_sha256"),
    ("COMMAND_MISMATCH", "command_sha256"),
    ("ENVIRONMENT_MISMATCH", "environment_digest"),
    ("HOSTILE_SET_MISMATCH", "hostile_set_sha256"),
)


class AuditInputError(ValueError):
    """An input was refused. The message is fixed text and never repeats the input."""


class Witness(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    pubkey_hex: str = Field(pattern=r"^[0-9a-f]{64}$")
    host_id: str = Field(pattern=r"^[a-z0-9:][a-z0-9:._-]{0,127}$")
    rootfs_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    active: bool
    operator_id: str | None = Field(default=None, pattern=r"^[a-z0-9][a-z0-9_-]{0,63}$")


_REGISTRY = TypeAdapter(
    dict[Annotated[str, Field(pattern=r"^[a-z0-9][a-z0-9._-]{0,127}$")], Witness]
)


@dataclass(frozen=True)
class Registry:
    witnesses: Mapping[str, Witness]
    sha256: str


@dataclass(frozen=True)
class ReceiptEntry:
    """One receipt. ``receipt_sha256`` covers every field in canonical form."""

    receipt_sha256: str
    role: Literal["accepted", "excluded", "refused"]
    reasons: list[str]
    witness_pubkey_hex: str | None
    registry_host_id_sha256: str | None


@dataclass(frozen=True)
class Timing:
    """Exact medians of the signed samples per accepting host, rounded only for output."""

    hosts_with_samples: int
    fastest_median_s: float | None
    slowest_median_s: float | None
    median_s: float | None
    spread_s: float | None
    remarks: list[str]


@dataclass(frozen=True)
class Group:
    verdict: QuorumVerdict
    caveats: list[str]
    votes: int
    refusals: list[str]
    missing: list[str]
    remarks: list[str]
    attempt_id_sha256: str
    problem_id_sha256: list[str]
    base_sha_sha256: list[str]
    patch_sha256: list[str]
    command_sha256: list[str]
    environment_digest_sha256: list[str]
    registry_rootfs_sha256: list[str]
    reported_verdict_labels: dict[str, int]
    score_min: float | None
    score_max: float | None
    timing: Timing
    receipts: list[ReceiptEntry]


@dataclass(frozen=True)
class Report:
    verdict: QuorumVerdict
    caveats: list[str]
    min_quorum: int
    wall_ratio_limit: float
    registry_sha256: str
    registry_witnesses: int
    receipts_read: int
    copies_ignored: int
    receipt_set_sha256: str
    groups: list[Group]
    excluded: list[ReceiptEntry]


# Input ------------------------------------------------------------------------------------


@contextmanager
def _open(path: Path) -> Generator[int]:
    """Open a file or directory without following a symlink in any component."""
    if ".." in path.parts:
        raise ValueError("parent traversal")
    absolute = path.absolute()
    root = Path(absolute.anchor)
    with directory_fd(root, absolute.relative_to(root).parent) as parent:
        fd = _open_at(parent, absolute.name)
    try:
        yield fd
    finally:
        os.close(fd)


def _open_at(parent: int, name: str) -> int:
    return os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC, dir_fd=parent)


def _read(fd: int, limit: int) -> bytes:
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        raise ValueError("not a regular file")
    with os.fdopen(fd, "rb", closefd=False) as handle:
        return bounded(handle, limit)


def _integer(token: str) -> int:
    # A larger integer could change its value when a model field turns it into a float.
    if len(token) > 20 or int(float(token)) != int(token):
        raise ValueError("integer out of range")
    return int(token)


def _number(token: str) -> float:
    value = float(token)
    if not math.isfinite(value) or Decimal(token) != Decimal(repr(value)):
        raise ValueError("number is not finite or not exact")
    return value


def _loads(raw: bytes) -> object:
    """Strict JSON. Raises only ``ValueError``."""
    try:
        return json.loads(
            raw.decode("utf-8"),
            parse_constant=_number,
            parse_float=_number,
            parse_int=_integer,
            object_pairs_hook=unique_json_object,
        )
    except (RecursionError, ArithmeticError) as exc:
        raise ValueError("invalid JSON") from exc


def load_registry(path: Path) -> Registry:
    """Load the trust root. The file must not be writable by group or others."""
    try:
        with _open(path) as fd:
            info = os.fstat(fd)
            if info.st_uid not in {0, os.geteuid()} or info.st_mode & 0o022:
                raise AuditInputError("registry refused: other users could change the file")
            raw = _read(fd, MAX_REGISTRY_BYTES)
        witnesses = _REGISTRY.validate_python(_loads(raw))
    except AuditInputError:
        raise
    except (OSError, ValueError):
        raise AuditInputError("registry refused: missing, unsafe or invalid file") from None
    if len(witnesses) > MAX_WITNESSES:
        raise AuditInputError("registry refused: too many entries")
    if len({witness.pubkey_hex for witness in witnesses.values()}) != len(witnesses):
        raise AuditInputError("registry refused: one key is listed for two daemons")
    if any(normalize_host_name(name) != name for name in witnesses):
        raise AuditInputError("registry refused: a daemon_id is not in canonical form")
    _check_hosts({witness.host_id for witness in witnesses.values()})
    return Registry(witnesses, hashlib.sha256(raw).hexdigest())


def _check_hosts(hosts: set[str]) -> None:
    """Refuse names that could make one machine look like two.

    ``harness.host_identity`` is not used: it also treats the name of the machine that runs the
    audit as special and may ask a resolver, so the result would depend on where it runs.
    """
    for host in sorted(hosts):
        if normalize_host_name(host) != host:
            raise AuditInputError("registry refused: a host_id is not in canonical form")
        if _is_ambiguous(host):
            raise AuditInputError("registry refused: a host_id is an unclear address or has a port")
        if _is_loopback(host):
            raise AuditInputError("registry refused: a host_id is a loopback name")
        short, dot, _ = host.partition(".")
        if dot and short in hosts:
            raise AuditInputError("registry refused: a short and a full host_id may be one host")


def _is_ambiguous(host: str) -> bool:
    """True for a colon or only numeric labels, unless the whole name is an IP address.

    Resolvers also read short, octal and hex forms such as ``127.1`` as IPv4 addresses.
    ``ipaddress`` accepts only the full decimal form. A name with any other label, such as
    ``rack.01``, cannot be an address.
    """
    try:
        ipaddress.ip_address(host)
    except ValueError:
        numeric = (re.fullmatch(r"[0-9]+|0x[0-9a-f]*", label) for label in host.split("."))
        return ":" in host or all(numeric)
    return False


def _is_loopback(host: str) -> bool:
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return (
            re.fullmatch(r"(.*\.)?localhost[46]?(\.localdomain)?|ip6-localhost", host) is not None
        )
    return address.is_loopback or address.is_unspecified


def load_bundle(path: Path) -> list[VerificationReceipt]:
    """Load every receipt, or fail. A receipt that cannot be read might be a rejection."""
    try:
        with _open(path) as fd:
            if stat.S_ISDIR(os.fstat(fd).st_mode):
                records = _read_directory(fd)
            else:
                # One split more than allowed, so that a file of newlines stays cheap.
                records = _read(fd, MAX_BATCH_BYTES).split(b"\n", MAX_RECEIPTS + 1)
                if not records[-1]:
                    records.pop()
    except AuditInputError:
        raise
    except (OSError, ValueError):
        raise AuditInputError("bundle refused: missing, unsafe or oversized input") from None
    if len(records) > MAX_RECEIPTS:
        raise AuditInputError("bundle refused: too many receipts")
    receipts = [_parse_receipt(index, raw) for index, raw in enumerate(records, start=1)]
    if sum(1 + len(r.hostile_attestations or ()) for r in receipts) > MAX_SIGNATURES:
        raise AuditInputError("bundle refused: too many signatures")
    return receipts


def _read_directory(directory: int) -> list[bytes]:
    with os.scandir(directory) as entries:
        names = sorted(entry.name for entry in islice(entries, MAX_RECEIPTS + 1))
    if len(names) > MAX_RECEIPTS:
        raise AuditInputError("bundle refused: too many receipts")
    if not all(name.endswith(".json") for name in names):
        raise AuditInputError("bundle refused: the directory has an entry that is not *.json")
    records: list[bytes] = []
    remaining = MAX_BATCH_BYTES
    for name in names:
        fd = _open_at(directory, name)
        try:
            records.append(_read(fd, min(MAX_BYTES, remaining)))
        finally:
            os.close(fd)
        remaining -= len(records[-1])
    return records


def _parse_receipt(index: int, raw: bytes) -> VerificationReceipt:
    try:
        if len(raw) > MAX_BYTES:
            raise ValueError("oversized receipt")
        # Strict JSON mode accepts wire datetimes and enum values, but no numeric strings.
        receipt = VerificationReceipt.model_validate_json(
            json.dumps(_loads(raw), allow_nan=False), strict=True
        )
        canonical_sha256(receipt)  # Refuses a time without a zone or outside the UTC range.
    except (ValueError, OverflowError, RecursionError):
        raise AuditInputError(f"bundle refused: receipt {index} is not valid") from None
    return receipt


# Audit ------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Row:
    digest: str
    receipt: VerificationReceipt
    witness: Witness | None
    authentic: bool
    refusals: list[str]
    not_a_vote: str | None

    @property
    def excluded(self) -> bool:
        return self.not_a_vote is not None and not self.refusals

    @property
    def accepted_by(self) -> Witness | None:
        return None if self.refusals or self.not_a_vote else self.witness

    @property
    def subject(self) -> tuple[str, str | None]:
        return self.receipt.problem_id, self.receipt.patch_sha256


def _judge(digest: str, r: VerificationReceipt, registry: Registry, reused: set[str]) -> _Row:
    """Judge one receipt alone. Dissent is checked for every receipt, whoever sent it."""
    refusals = set(reused)
    if r.verdict is not Verdict.PASS:
        refusals.add("VERDICT_NOT_PASS")
    if r.security_acceptance is not True:
        refusals.add("NOT_SECURITY_ACCEPTED")
    if r.evidence_level < EvidenceLevel.VERIFIED_ORACLE:
        refusals.add("EVIDENCE_BELOW_VERIFIED_ORACLE")
    if not receipt_id_matches_content(r):
        refusals.add("RECEIPT_ID_MISMATCH")
    # Without pins this shows only that the holder of the named key signed this content.
    authentic = verify_receipt_signature(r)
    if not authentic:
        refusals.add("UNSIGNED" if r.signature_hex is None else "SIGNATURE_INVALID")
    witness = registry.witnesses.get(r.daemon_id or "")
    not_a_vote = None
    if witness is None:
        not_a_vote = "DAEMON_NOT_LISTED"
    elif r.signer_pubkey_hex is not None and r.signer_pubkey_hex != witness.pubkey_hex:
        refusals.add("KEY_MISMATCH")
        authentic = False
    elif not witness.active:
        not_a_vote = "WITNESS_INACTIVE"
    return _Row(digest, r, witness, authentic, sorted(refusals), not_a_vote)


def _reused(receipts: Mapping[str, VerificationReceipt]) -> dict[str, set[str]]:
    """Codes per receipt for a run ID or nonce that another receipt also uses."""
    users: dict[tuple[str, str], set[str]] = defaultdict(set)
    for digest, r in receipts.items():
        for run in (r, *(r.hostile_attestations or ())):
            if run.run_id is not None:
                users["RUN_ID_REUSED", run.run_id].add(digest)
            if run.request_nonce is not None:
                users["REQUEST_NONCE_REUSED", run.request_nonce].add(digest)
    found: dict[str, set[str]] = defaultdict(set)
    for (code, _), digests in users.items():
        if len(digests) > 1:
            for digest in digests:
                found[digest].add(code)
    return found


def _timing(votes: Sequence[tuple[Witness, VerificationReceipt]], wall_ratio: float) -> Timing:
    samples: dict[str, list[Fraction]] = defaultdict(list)
    for witness, r in votes:
        samples[witness.host_id].extend(Fraction(value) for value in r.timing_samples_s or ())
    medians = [median(values) for values in samples.values() if values]
    remarks: list[str] = []
    if medians and max(medians) > min(medians) * Fraction(wall_ratio):
        remarks.append("TIMING_SPREAD_EXCEEDED")
    if samples and (len(medians) < len(samples) or len(medians) < 2):
        remarks.append("TIMING_INCOMPLETE")
    if not medians:
        return Timing(0, None, None, None, None, remarks)
    return Timing(
        len(medians),
        float(min(medians)),
        float(max(medians)),
        float(median(medians)),
        float(max(medians) - min(medians)),
        remarks,
    )


def _audit_group(
    rows: Sequence[_Row], *, min_quorum: int, wall_ratio: float, all_authentic: bool
) -> Group:
    receipts = [row.receipt for row in rows]
    votes = [(row.accepted_by, row.receipt) for row in rows if row.accepted_by is not None]
    hosts = {witness.host_id for witness, _ in votes}
    rootfs = {witness.rootfs_sha256 for witness, _ in votes}

    def stated(name: str) -> set[str]:
        return {value for r in receipts if (value := getattr(r, name)) is not None}

    refusals = {code for row in rows for code in row.refusals}
    refusals |= {code for code, name in _PEER_FIELDS if len(stated(name)) > 1}
    if len(rootfs) > 1:
        refusals.add("ROOTFS_MISMATCH")
    if not all_authentic:
        refusals.add("UNAUTHENTICATED_RECEIPT_IN_BUNDLE")
    result = policy.tally(
        (w.operator_id or w.host_id for w, _ in votes), min_quorum, bool(refusals)
    )
    missing = [] if result.enough else ["NOT_ENOUGH_HOSTS"]

    # Adding 0.0 turns -0.0 into 0.0. Copies that differ only in this sign have one digest.
    scores = [r.metric_value + 0.0 for _, r in votes if r.metric_value is not None]
    timing = _timing(votes, wall_ratio)
    remarks = set(timing.remarks)
    if len(votes) > len(hosts):
        remarks.add("HOST_COUNTED_ONCE")
    if result.count < len(hosts):
        remarks.add("OPERATOR_COUNTED_ONCE")
    if len(set(scores)) > 1:
        remarks.add("SCORES_DIFFER")
    verdict: QuorumVerdict = (
        "QUORUM_VERIFIED"
        if result.approved
        else "QUORUM_REFUSED"
        if refusals
        else "QUORUM_INCOMPLETE"
    )
    return Group(
        verdict=verdict,
        caveats=_caveats(verdict),
        votes=result.count,
        refusals=sorted(refusals),
        missing=missing,
        remarks=sorted(remarks),
        attempt_id_sha256=sha256_text(receipts[0].attempt_id),
        problem_id_sha256=sorted(map(sha256_text, stated("problem_id"))),
        base_sha_sha256=sorted(map(sha256_text, stated("replayed_from_base_sha"))),
        patch_sha256=sorted(stated("patch_sha256")),
        command_sha256=sorted(stated("command_sha256")),
        environment_digest_sha256=sorted(map(sha256_text, stated("environment_digest"))),
        registry_rootfs_sha256=sorted(rootfs),
        reported_verdict_labels=dict(Counter(r.verdict.value for r in receipts)),
        score_min=min(scores, default=None),
        score_max=max(scores, default=None),
        timing=timing,
        receipts=[_entry(row) for row in rows],
    )


def _entry(row: _Row) -> ReceiptEntry:
    accepted = row.accepted_by
    return ReceiptEntry(
        receipt_sha256=row.digest,
        role="refused" if row.refusals else "excluded" if row.excluded else "accepted",
        reasons=row.refusals + ([row.not_a_vote] if row.not_a_vote else []),
        witness_pubkey_hex=accepted.pubkey_hex if accepted else None,
        registry_host_id_sha256=sha256_text(accepted.host_id) if accepted else None,
    )


def _link_same_patch(groups: Mapping[str, Group], rows: Sequence[_Row]) -> list[Group]:
    """Apply rule 2. ``groups`` holds the results of the other rules by ``attempt_id``."""
    attempts: dict[tuple[str, str | None], set[str]] = defaultdict(set)
    for row in rows:
        attempts[row.subject].add(row.receipt.attempt_id)
    related: dict[str, set[str]] = defaultdict(set)
    for ids in attempts.values():
        for attempt_id in ids:
            related[attempt_id] |= ids - {attempt_id}
    linked: list[Group] = []
    for attempt_id, group in groups.items():
        others = [groups[other].verdict for other in related[attempt_id]]
        if any(verdict != "QUORUM_VERIFIED" for verdict in others):
            refusals = sorted([*group.refusals, "SAME_PATCH_UNRESOLVED"])
            group = replace(group, verdict="QUORUM_REFUSED", caveats=[], refusals=refusals)
        elif others:
            group = replace(group, remarks=sorted([*group.remarks, "SAME_PATCH_IN_OTHER_ATTEMPT"]))
        linked.append(group)
    return sorted(linked, key=lambda group: group.attempt_id_sha256)


def _caveats(verdict: QuorumVerdict) -> list[str]:
    return list(VERIFIED_CAVEATS) if verdict == "QUORUM_VERIFIED" else []


def audit(
    receipts: Sequence[VerificationReceipt],
    registry: Registry,
    *,
    min_quorum: int = 2,
    wall_ratio: float = 2.0,
) -> Report:
    """Audit a loaded bundle. The order of the receipts does not matter."""
    if type(min_quorum) is not int or min_quorum < 2:
        raise AuditInputError("min_quorum must be an integer of at least 2")
    if type(wall_ratio) not in (int, float) or not 1 <= wall_ratio <= sys.float_info.max:
        raise AuditInputError("wall_ratio must be a finite number of at least 1")
    owners: dict[str, str | None] = {}
    for entry in registry.witnesses.values():
        if owners.setdefault(entry.host_id, entry.operator_id) != entry.operator_id:
            raise AuditInputError("conflicting operators for one host")
    if None in owners.values() and any(owners.values()):
        raise AuditInputError("partial operator registry")
    unique = {canonical_sha256(r): r for r in receipts}
    reused = _reused(unique)
    rows = [
        _judge(digest, r, registry, reused.get(digest, set()))
        for digest, r in sorted(unique.items())
    ]
    all_authentic = all(row.authentic for row in rows)
    grouped = [row for row in rows if not row.excluded]
    by_attempt: dict[str, list[_Row]] = defaultdict(list)
    for row in grouped:
        by_attempt[row.receipt.attempt_id].append(row)
    alone = {
        attempt_id: _audit_group(
            group, min_quorum=min_quorum, wall_ratio=wall_ratio, all_authentic=all_authentic
        )
        for attempt_id, group in by_attempt.items()
    }
    groups = _link_same_patch(alone, grouped)
    found = {group.verdict for group in groups}
    verdict: QuorumVerdict = (
        "QUORUM_REFUSED"
        if "QUORUM_REFUSED" in found
        else "QUORUM_VERIFIED"
        if found == {"QUORUM_VERIFIED"}
        else "QUORUM_INCOMPLETE"  # Also without any group.
    )
    return Report(
        verdict=verdict,
        caveats=_caveats(verdict),
        min_quorum=min_quorum,
        wall_ratio_limit=float(wall_ratio),
        registry_sha256=registry.sha256,
        registry_witnesses=len(registry.witnesses),
        receipts_read=len(receipts),
        copies_ignored=len(receipts) - len(unique),
        receipt_set_sha256=canonical_sha256(sorted(unique)),
        groups=groups,
        excluded=[_entry(row) for row in rows if row.excluded],
    )


# Output -----------------------------------------------------------------------------------


def _codes(report: Report) -> list[str]:
    found = {
        code for group in report.groups for code in group.refusals + group.missing + group.remarks
    }
    entries = [entry for group in report.groups for entry in group.receipts] + report.excluded
    found.update(code for entry in entries for code in entry.reasons)
    return sorted(found)


def render_json(report: Report) -> str:
    payload = asdict(report) | {
        "schema": REPORT_SCHEMA,
        "markdown_sha256": sha256_text(render_markdown(report)),
        "explanations": {code: EXPLANATIONS[code] for code in _codes(report)},
        "basis": {
            "signed": SIGNED_FIELDS_USED,
            "signed_as_outcome_only": SIGNED_AS_OUTCOME_ONLY,
            "signed_reported_only": SIGNED_FIELDS_REPORTED_ONLY,
            "unsigned": UNSIGNED_FIELDS_USED,
            "registry_only": REGISTRY_ONLY_FACTS,
        },
        "notes": NOTES,
    }
    return json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"


def render_markdown(report: Report) -> str:
    """Only fixed text, codes, numbers and digests. No text from the inputs."""
    lines = [
        "# Witness quorum audit",
        "",
        f"This page counts only together with `{REPORT_JSON}`, and only if `markdown_sha256` in "
        "that file is the SHA-256 of this one.",
        "",
        f"Verdict: **{report.verdict}**",
        *(f"- {caveat}" for caveat in report.caveats),
        "",
        f"- Quorum: {report.min_quorum} independently operated hosts",
        f"- Receipts read: {report.receipts_read}, copies ignored: {report.copies_ignored}, "
        f"excluded: {len(report.excluded)}",
        f"- Receipt set SHA-256: `{report.receipt_set_sha256}`",
        f"- Registry SHA-256: `{report.registry_sha256}` ({report.registry_witnesses} entries)",
        f"- Timing limit: slowest / fastest host median <= {report.wall_ratio_limit}",
        "",
        "Basis of the verdict:",
        "",
        f"- Signed by the Witness: {', '.join(SIGNED_FIELDS_USED)}",
        f"- Signed as an outcome only: {', '.join(SIGNED_AS_OUTCOME_ONLY)}",
        f"- Signed, reported only: {', '.join(SIGNED_FIELDS_REPORTED_ONLY)}",
        f"- Not signed: {', '.join(UNSIGNED_FIELDS_USED)}",
        f"- From the registry only: {', '.join(REGISTRY_ONLY_FACTS)}",
        *(f"- {note}" for note in NOTES),
    ]
    for number, group in enumerate(report.groups, start=1):
        timing = group.timing
        lines += [
            "",
            f"## Group {number}",
            "",
            f"Verdict: **{group.verdict}**",
            *(f"- {caveat}" for caveat in group.caveats),
            "",
            f"- Votes: {group.votes} of {report.min_quorum} needed",
            f"- Refusals: {', '.join(group.refusals) or 'none'}",
            f"- Missing: {', '.join(group.missing) or 'none'}",
            f"- Remarks: {', '.join(group.remarks) or 'none'}",
            "- Reported verdict labels: "
            + ", ".join(f"{name} {n}" for name, n in sorted(group.reported_verdict_labels.items())),
            f"- Attempt ID SHA-256 (not signed): `{group.attempt_id_sha256}`",
            f"- Problem ID SHA-256: {_digests(group.problem_id_sha256)}",
            f"- Base SHA-256: {_digests(group.base_sha_sha256)}",
            f"- Patch SHA-256: {_digests(group.patch_sha256)}",
            f"- Command SHA-256: {_digests(group.command_sha256)}",
            f"- Environment digest SHA-256: {_digests(group.environment_digest_sha256)}",
            f"- Rootfs SHA-256 (registry only): {_digests(group.registry_rootfs_sha256)}",
            f"- Signed scores: {group.score_min} to {group.score_max}",
            f"- Timing: {timing.hosts_with_samples} hosts with samples, median {timing.median_s} s, "
            f"spread {timing.spread_s} s",
            *_table(group.receipts),
        ]
    if report.excluded:
        lines += ["", "## Excluded receipts, never votes", *_table(report.excluded)]
    codes = _codes(report)
    if codes:
        lines += ["", "## Codes", "", *(f"- `{code}`: {EXPLANATIONS[code]}" for code in codes)]
    return "\n".join(lines) + "\n"


def _table(entries: Sequence[ReceiptEntry]) -> list[str]:
    rows = (
        f"| `{e.receipt_sha256}` | {e.role} | {', '.join(e.reasons) or 'none'} |" for e in entries
    )
    return ["", "| Receipt SHA-256 | Role | Reasons |", "| --- | --- | --- |", *rows]


def _digests(values: Sequence[str]) -> str:
    return ", ".join(f"`{value}`" for value in values) or "none"


def _publish_new(parent: int, name: str, text: str) -> None:
    """Publish a complete file under a new name. Fails if the name exists.

    The temporary file has no name, so nobody else can replace it and nothing needs removing.
    """
    unnamed = getattr(os, "O_TMPFILE", None)
    if unnamed is None:
        raise OSError(errno.ENOTSUP, "unnamed temporary files are not supported")
    fd = os.open(".", unnamed | os.O_WRONLY | os.O_CLOEXEC, 0o644, dir_fd=parent)
    with os.fdopen(fd, "wb") as handle:
        handle.write(text.encode("utf-8"))
        handle.flush()
        os.fsync(fd)
        # Following this link gives the open file itself, not a lookup by name.
        os.link(f"/proc/self/fd/{fd}", name, dst_dir_fd=parent, follow_symlinks=True)
    os.fsync(parent)


class ReportExistsError(FileExistsError):
    """A report file was already there, and nothing was written."""


def publish(report: Report, directory: Path) -> None:
    """Write both files into an existing directory, JSON last. Never replaces or removes one."""
    absolute = directory.absolute()
    root = Path(absolute.anchor)
    with directory_fd(root, absolute.relative_to(root)) as parent:
        for name in (REPORT_MARKDOWN, REPORT_JSON):
            with suppress(FileNotFoundError):
                os.stat(name, dir_fd=parent, follow_symlinks=False)
                raise ReportExistsError("a report already exists")
        _publish_new(parent, REPORT_MARKDOWN, render_markdown(report))
        _publish_new(parent, REPORT_JSON, render_json(report))
