"""SRPS v0.1. Offline checks validate pinned records, not scientific truth.

Build input is JSON matching Bundle. Report grammar is deliberately conservative:
each nonblank line is an assertion ending in [claim_id], with one sentence per line.

The reader supplies what a bundle cannot prove about itself: trusted publisher and Witness
keys and, for claims labelled independently replicated, a quorum audit. This layer may not
import ``cluster.witness_quorum_audit``, so ``scripts/srps.py`` passes it in.

Empirical bundles are never ``VALID`` in v0.1. The scan here refuses recognizable personal
records but cannot show that none are present, so an independent privacy gate is still needed.
``Result.gaps`` names each missing piece in fixed text.

Declared but not proven: that graders were blind to each other, that the supplied prompts,
traces and development data are all that agents saw, that the sealed IDs are the whole split
behind ``split_sha256``, and that a recomputation listed in the lock was run.
"""

import json
import os
import re
import secrets
import shlex
import shutil
import stat
import string
import unicodedata
from collections import Counter
from collections.abc import Callable, Collection, Generator, Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import datetime
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from typing import Annotated, Any, Literal, Never, cast

from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt, PositiveInt, field_validator

from swarmlab.core.srps_harness_rsi import (
    baseline_recomputation_status,
    classify_srps_verdict,
    heldout_blinding_issues,
    keys_disjoint,
    quorum_claim_status,
)

from . import ed25519
from .atomic import atomic_place_new
from .hashing import canonical_json_bytes as encode
from .hashing import compute_receipt_id
from .models import (
    Verdict,
    VerificationReceipt,
    hostile_set_digest,
    verify_receipt_signature,
)
from .secret_guard import detect_credential, detect_in_object, normalize_for_detection

ID_DOMAIN = b"swarmlab:srps-publication-id:v0.1\0"
SIGN_DOMAIN = b"swarmlab:srps-publication:v0.1\0"
MANIFEST = "publication_manifest.json"
LOCK = "replication_harness.lock.json"
ROOTS = {
    "report": "report.md",
    "corpus": "corpus_manifest.json",
    "graph": "claim_graph.json",
    "ledger": "dead_end_ledger.json",
    "audit": "anti_slop_audit.json",
}
RECEIPTS = "witness_receipts"
LIMIT = 8 * 1024 * 1024
Digest = Annotated[str, Field(pattern="^[a-f0-9]{64}$")]
Commit = Annotated[str, Field(pattern="^[a-f0-9]{40}$")]
Text = Annotated[str, Field(pattern=r"\S")]
Identifier = Annotated[str, Field(pattern=r"^[A-Za-z0-9_.:-]{1,128}$")]
Tier = Literal[
    "executable",
    "computational",
    "animal",
    "mechanistic",
    "human_effect",
    "observational",
    "rct",
    "meta_analysis",
    "empirical",
]
_HUMAN = {"human_effect", "observational", "rct", "meta_analysis"}
_COMPUTE = {"measurement", "recomputation"}
_ALLOWED = {
    "executable": {"measurement"},
    "computational": _COMPUTE | {"computational"},
    "human_effect": _HUMAN,
    "observational": _HUMAN,
    "rct": {"rct"},
    "meta_analysis": {"meta_analysis"},
    "animal": {"animal"},
    "mechanistic": {"mechanistic"},
    "empirical": _HUMAN | {"animal", "mechanistic", "empirical"},
}
Certainty = Literal["very_low", "low", "moderate", "high"]
_RANK: dict[Certainty, int] = {"very_low": 0, "low": 1, "moderate": 2, "high": 3}
# Takes every receipt and maps receipt_id to the witness_quorum_audit verdict of its attempt.
type QuorumAudit = Callable[[Sequence[VerificationReceipt]], Mapping[str, str]]
Outcome = Literal[
    "promoted", "verified_not_promoted", "screened_out", "rejected", "no_patch", "infra_error"
]


class Record(BaseModel):
    model_config = ConfigDict(
        strict=True, extra="forbid", allow_inf_nan=False, serialize_by_alias=True
    )


class Model(Record):
    served_model: Text
    role: Text


class Swarm(Record):
    code_commit: Commit
    models: list[Model] = Field(min_length=1)
    episodes: NonNegativeInt
    spend_basis: Text
    spend_usd: str = Field(pattern=r"^[0-9]+(\.[0-9]+)?$", max_length=128)

    @field_validator("spend_usd")
    @classmethod
    def money(cls, value: str) -> str:
        amount = Decimal(value)
        if not amount.is_finite() or amount < 0:
            raise ValueError("invalid spend")
        return value


class Heldout(Record):
    status: Literal["sealed", "public_benchmark", "not_applicable"]
    split_sha256: Digest | None
    sealed_runs: NonNegativeInt


class Metadata(Record):
    schema_id: Literal["swarmlab-srps/v0.1"] = Field(alias="schema")
    version: PositiveInt
    parent_publication_id: Digest | None
    track_class: Literal["executable", "empirical"]
    track_id: Identifier
    topic: Text
    created_at: str = Field(pattern=r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$")
    swarm: Swarm
    heldout: Heldout
    limitations: list[Text] = Field(min_length=1)

    @field_validator("created_at")
    @classmethod
    def timestamp(cls, value: str) -> str:
        datetime.fromisoformat(value)
        return value


class File(Record):
    bytes: NonNegativeInt
    sha256: Digest


class Signature(Record):
    algorithm: Literal["ed25519"]
    signer_role: Literal["publisher"]
    public_key_hex: Digest
    signature_hex: str = Field(pattern="^[a-f0-9]{128}$")


class Manifest(Metadata):
    publication_id: Digest
    files: dict[str, File]
    signature: Signature


class Source(Record):
    title: Text
    study_id: Text
    tier: Tier
    text: Text
    sha256: Digest
    licence: Text
    fetch_receipt: Text
    retracted: bool


class Corpus(Record):
    sources: dict[Text, Source]
    registry: dict[Text, Text]  # identifier -> pinned title
    lookup_failed: list[Text] = Field(default_factory=list)
    search_strategy: Text | None = None
    search_date: Text | None = None
    exclusion_rules: Text | None = None


class Resolution(Record):
    """Why a conflicting study does not decide the claim, and which cited study shows it."""

    reason: Text
    source_id: Text


class Citation(Record):
    source_id: Text
    quote: Text
    offset: NonNegativeInt
    contradicts: bool = False
    certainty: Certainty | None = None
    resolution: Resolution | None = None


class Measurement(Record):
    receipt_id: Digest


class Recomputed(Record):
    recomputation_id: Identifier


class Claim(Record):
    tier: Tier
    status: Literal["supported", "consensus", "frontier", "refuted", "independently_replicated"]
    evidence: list[Citation | Measurement | Recomputed] = Field(
        default_factory=list[Citation | Measurement | Recomputed]
    )
    disclosures: list[Text] = Field(default_factory=list)
    certainty: Certainty | None = None
    prediction: Text | None = None
    comparative: bool = False
    matched_blocks: NonNegativeInt = 0
    analysis_unit: Text | None = None


class Graph(Record):
    claims: dict[Identifier, Claim] = Field(min_length=1)
    conflicts: Text


class Episode(Record):
    outcome: Outcome | None = None
    hypothesis: Text
    conditions: Text
    evidence: Text
    retry: Text
    receipts: list[Digest] = Field(default_factory=list)


class Ledger(Record):
    started: NonNegativeInt
    totals: dict[Outcome, NonNegativeInt]
    episodes: dict[Identifier, Episode]
    screened: list[Text] = Field(default_factory=list)
    excluded: dict[Text, Text] = Field(default_factory=dict)
    included: list[Text] = Field(default_factory=list)


class Check(Record):
    version: Text
    inputs: list[Digest] = Field(min_length=1)
    result: Literal["pass", "fail", "flag", "not_applicable", "skipped", "lookup_failed"] | None = (
        None
    )
    unaffected_reason: Text | None = None
    reason: Text | None = None
    affected_claims: list[Identifier] = Field(default_factory=list)


class Judgement(Record):
    tier: Tier
    certainty: Certainty
    reason: Text


class Grader(Record):
    grader_id: Text
    family: Text
    judgements: dict[Identifier, Judgement]


class Disagreement(Record):
    claim_id: Identifier
    field: Literal["tier", "certainty"]
    note: Text


class Audit(Record):
    checks: dict[Identifier, Check]
    graders: list[Grader] = Field(default_factory=list[Grader])
    disagreements: list[Disagreement] = Field(default_factory=list[Disagreement])
    # A signed run of the unmodified base (empty patch) on the locked harness.
    baseline_receipt_id: Digest | None = None
    sealed_ids: list[Text] = Field(default_factory=list)
    sealed_digests: list[Digest] = Field(default_factory=list)
    prompts: list[str] = Field(default_factory=list)
    traces: list[str] = Field(default_factory=list)
    dev_data: list[str] = Field(default_factory=list)
    consent_receipt: Text | None = None


class Harness(Record):
    repo_url: Text
    base_commit: Commit
    problem_id: Identifier
    patch_sha256: Digest
    verifier_command: list[Text] = Field(min_length=1)
    metric: Text
    direction: Literal["maximize", "minimize"]
    environment_digest: Digest
    dataset_digests: list[Digest]
    replicate_count: PositiveInt
    noise_floor: float = Field(ge=0)  # Absolute, in units of the metric.
    baseline_metric: float | None = None
    hostile_mutants: list[Digest]
    recomputations: dict[Identifier, Digest] = Field(default_factory=dict)


class Bundle(Record):
    metadata: Metadata
    report: Text
    corpus: Corpus
    graph: Graph
    ledger: Ledger
    audit: Audit
    harness: Harness | None = None
    receipts: list[VerificationReceipt] = Field(default_factory=list[VerificationReceipt])


class Result(Record):
    verdict: Literal["VALID", "REFUSED", "INCOMPLETE", "UNUSABLE"]
    codes: list[str]
    gaps: list[str] = Field(default_factory=list)

    @property
    def exit_code(self) -> int:
        return {"VALID": 0, "REFUSED": 1, "INCOMPLETE": 2, "UNUSABLE": 4}[self.verdict]


def _unique(items: list[tuple[str, Any]]) -> dict[str, Any]:
    obj = dict(items)
    if len(obj) != len(items):
        raise ValueError("duplicate key")
    return obj


def _invalid(_: str) -> Never:
    raise ValueError("invalid number")


def parse(raw: bytes) -> dict[str, Any]:
    if len(raw) > LIMIT:
        raise ValueError("oversized JSON")
    obj: dict[str, Any] = json.loads(
        raw.decode(), object_pairs_hook=_unique, parse_constant=_invalid
    )
    if type(obj) is not dict:
        raise ValueError("object required")
    json.dumps(obj, allow_nan=False, ensure_ascii=False).encode()
    return obj


DIR = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_NONBLOCK


@contextmanager
def _directory(path: Path, parent: int | None = None) -> Generator[int, None, None]:
    fd = os.open("/" if path.is_absolute() else ".", DIR, dir_fd=parent)
    try:
        for part in path.parts[int(path.is_absolute()) :]:
            if part == "..":
                raise ValueError("unsafe path")
            child = os.open(part, DIR, dir_fd=fd)
            os.close(fd)
            fd = child
        yield fd
    finally:
        os.close(fd)


def _read(fd: int, name: str, private: bool = False) -> bytes:
    before = os.stat(name, dir_fd=fd, follow_symlinks=False)
    if not stat.S_ISREG(before.st_mode):
        raise ValueError("not regular")
    with os.fdopen(
        os.open(name, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW, dir_fd=fd), "rb"
    ) as f:
        info = os.fstat(f.fileno())
        if (
            not stat.S_ISREG(info.st_mode)
            or not os.path.samestat(before, info)
            or (private and info.st_mode & 0o077)
        ):
            raise ValueError("unsafe file")
        data = f.read(LIMIT + 1)
        if len(data) > LIMIT:
            raise ValueError("oversized file")
        return data


def read_input(path: Path, private: bool = False) -> bytes:
    with _directory(path.parent) as fd:
        return _read(fd, path.name, private)


def _write(fd: int, name: str, raw: bytes) -> None:
    with os.fdopen(
        os.open(
            name,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_NONBLOCK,
            0o600,
            dir_fd=fd,
        ),
        "wb",
    ) as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())


def _publish(path: Path, files: dict[str, bytes]) -> None:
    if path.name in ("", "..") or sum(map(len, files.values())) > LIMIT:
        raise ValueError("invalid output")
    with _directory(path.parent) as parent:
        stage = ".srps-" + secrets.token_hex(16)
        os.mkdir(stage, 0o700, dir_fd=parent)
        try:
            with _directory(Path(stage), parent) as fd:
                nested = {k.split("/")[1]: v for k, v in files.items() if "/" in k}
                if nested:
                    os.mkdir(RECEIPTS, 0o700, dir_fd=fd)
                    with _directory(Path(RECEIPTS), fd) as sub:
                        for name, data in nested.items():
                            _write(sub, name, data)
                        os.fsync(sub)
                for name, data in files.items():
                    if "/" not in name:
                        _write(fd, name, data)
                os.fsync(fd)
            root = Path("/proc/self/fd") / str(parent)
            atomic_place_new(root / stage, root / path.name)
        except BaseException:
            shutil.rmtree(stage, dir_fd=parent)
            raise
        os.fsync(parent)


def publish_result(path: Path, result: Result) -> None:
    _publish(
        path,
        {
            "verification.json": encode(result.model_dump()),
            "verification.md": (
                "# "
                + result.verdict
                + "\n"
                + "".join("- " + c + "\n" for c in (*result.codes, *result.gaps))
            ).encode(),
        },
    )


def _sha(data: bytes) -> str:
    return sha256(data).hexdigest()


def _index(files: dict[str, bytes]) -> dict[str, dict[str, Any]]:
    return {name: {"bytes": len(raw), "sha256": _sha(raw)} for name, raw in files.items()}


def _components(bundle: Bundle) -> dict[str, bytes]:
    obj = bundle.model_dump(mode="json", by_alias=True)
    files = {name: encode(obj[key]) for key, name in ROOTS.items()}
    files["report.md"] = bundle.report.encode()
    if bundle.harness:
        files[LOCK] = encode(obj["harness"])
    return files


def component_digests(bundle: Bundle) -> dict[str, str]:
    """Digests of the published files, for authors to name as the inputs of audit checks."""
    return {k: _sha(v) for k, v in _components(bundle).items() if k != ROOTS["audit"]}


def build_srps_bundle(bundle: Bundle, output_dir: Path, publisher_seed: bytes) -> str:
    obj = bundle.model_dump(mode="json", by_alias=True)
    bundle = Bundle.model_validate(obj)
    if bundle.metadata.track_class == "executable" and not bundle.receipts:
        raise ValueError("missing receipts")
    if not bundle.harness and (
        bundle.receipts
        or any(isinstance(e, Recomputed) for c in bundle.graph.claims.values() for e in c.evidence)
    ):
        raise ValueError("missing lock")
    files = _components(bundle)
    key = ed25519.keypair_from_seed(publisher_seed)
    for r in bundle.receipts:
        name = f"{RECEIPTS}/{r.receipt_id}.json"
        if (
            not re.fullmatch("[a-f0-9]{64}", r.receipt_id)
            or name in files
            or not keys_disjoint(
                (key.public_key_hex,),
                (r.signer_pubkey_hex,) if r.signer_pubkey_hex else (),
            )
        ):
            raise ValueError("invalid receipt identity")
        files[name] = encode(r.model_dump(mode="json"))
    payload = {**obj["metadata"], "files": _index(files)}
    pid = _sha(ID_DOMAIN + encode(payload))
    payload["publication_id"] = pid
    payload["signature"] = {
        "algorithm": "ed25519",
        "signer_role": "publisher",
        "public_key_hex": key.public_key_hex,
        "signature_hex": key.sign(SIGN_DOMAIN + encode(payload)).hex(),
    }
    files[MANIFEST] = encode(payload)
    _publish(output_dir, files)
    return pid


NOT_RUN = "CHECK_NOT_RUN"
NO_LOOKUP = "CITATION_LOOKUP_FAILED"
NO_QUORUM = "QUORUM_INCOMPLETE"
INCOMPLETE = {NOT_RUN, NO_LOOKUP, NO_QUORUM}
UNACCOUNTED = "DEAD_ENDS_UNACCOUNTED"
OVERREACH = "TIER_OVERREACH"
PRIVACY_GAP = "No independent privacy gate has reviewed the empirical content."
FORGED = "RECEIPT_UNSIGNED_OR_FORGED"
UNSUPPORTED = "UNSUPPORTED_CLAIM"
MISMATCH = "FILE_SET_MISMATCH"
INVALID = "MANIFEST_SIGNATURE_INVALID"
ERRORS = (ValueError, TypeError, OverflowError, RecursionError, OSError, KeyError)


class Findings(set[str]):
    """Codes, plus fixed text for each reason a bundle is incomplete."""

    def __init__(self) -> None:
        super().__init__()
        self.gaps: set[str] = set()

    def gap(self, text: str, code: str = NOT_RUN) -> None:
        self.add(code)
        self.gaps.add(text)


def _result(codes: Findings) -> Result:
    verdict = cast(
        Literal["VALID", "REFUSED", "INCOMPLETE", "UNUSABLE"],
        classify_srps_verdict(codes, INCOMPLETE),
    )
    return Result(
        verdict=verdict,
        codes=sorted(codes),
        gaps=sorted(codes.gaps),
    )


def _load(fd: int, m: Manifest) -> dict[str, bytes]:
    names = set(os.listdir(fd)) - {MANIFEST}
    if not set(ROOTS.values()) <= names or names - set(ROOTS.values()) - {LOCK, RECEIPTS}:
        raise ValueError("unexpected layout")
    if (m.track_class == "executable" and RECEIPTS not in names) or (
        RECEIPTS in names and LOCK not in names
    ):
        raise ValueError("missing execution data")
    files = {name: _read(fd, name) for name in names - {RECEIPTS}}
    if RECEIPTS in names:
        with _directory(Path(RECEIPTS), fd) as sub:
            ids = os.listdir(sub)
            if not ids:
                raise ValueError("empty receipts")
            total = 0
            for name in ids:
                if not re.fullmatch(r"[a-f0-9]{64}\.json", name):
                    raise ValueError("receipt path")
                raw = _read(sub, name)
                total += len(raw)
                if total > LIMIT:
                    raise ValueError("oversized receipts")
                files[f"{RECEIPTS}/{name}"] = raw
    if _index(files) != m.model_dump()["files"] or sum(map(len, files.values())) > LIMIT:
        raise ValueError("inventory")
    return files


def _receipts(b: Bundle, pins: Collection[str], codes: Findings) -> dict[str, VerificationReceipt]:
    lock = b.harness
    valid: dict[str, VerificationReceipt] = {}
    named: dict[str, set[str | None]] = {}
    for episode in b.ledger.episodes.values():
        for rid in (episode.evidence, *episode.receipts):
            named.setdefault(rid, set()).add(episode.outcome)
        if not set(episode.receipts) <= {r.receipt_id for r in b.receipts}:
            codes.add(UNACCOUNTED)
    for r in b.receipts:
        # Only the outcome is signed, not the label, so every non-PASS receipt is dissent.
        if r.verdict != Verdict.PASS:
            allowed: set[str | None] = {"rejected", "verified_not_promoted"}
            if r.verdict == Verdict.TIMEOUT:
                allowed.add("infra_error")
            outcomes = named.get(r.receipt_id)
            if not outcomes or not outcomes <= allowed:
                codes.add(UNACCOUNTED)
        if (
            r.security_acceptance is not True
            or r.sandbox_kind == "local_process"
            or not verify_receipt_signature(r, trusted_pubkeys=pins, require_signed=True)
            or compute_receipt_id(r) != r.receipt_id
        ):
            codes.add(FORGED)
            continue
        baseline = r.receipt_id == b.audit.baseline_receipt_id
        if not lock or (
            r.problem_id,
            r.replayed_from_base_sha,
            r.patch_sha256,
            r.command_sha256,
            r.environment_digest,
            r.hostile_set_sha256,
        ) != (
            lock.problem_id,
            lock.base_commit,
            _sha(b"") if baseline else lock.patch_sha256,
            _sha(shlex.join(lock.verifier_command).encode()),
            lock.environment_digest,
            hostile_set_digest(lock.hostile_mutants) if lock.hostile_mutants else None,
        ):
            codes.add("RECEIPT_BINDING_MISMATCH")
        valid[r.receipt_id] = r
    return valid


def _ledger(b: Bundle, codes: Findings) -> None:
    ldg = b.ledger
    counts = Counter(e.outcome for e in ldg.episodes.values())
    if (
        None in counts
        or len(ldg.totals) != 6
        or not (
            ldg.started
            == b.metadata.swarm.episodes
            == len(ldg.episodes)
            == sum(ldg.totals.values())
        )
        or any(counts[k] != v for k, v in ldg.totals.items())
    ):
        codes.add(UNACCOUNTED)
    if b.metadata.track_class == "empirical":
        if (
            Counter(ldg.screened) != Counter([*ldg.included, *ldg.excluded])
            or set(ldg.included) != set(b.corpus.sources)
            or len(set(ldg.screened)) != len(ldg.screened)
        ):
            codes.add(UNACCOUNTED)
        if not all((b.corpus.search_strategy, b.corpus.search_date, b.corpus.exclusion_rules)):
            codes.gap("The search strategy, date or exclusion rules are missing.")
        if len({_fold(s.study_id) for s in b.corpus.sources.values()}) != len(ldg.included):
            codes.add(UNSUPPORTED)


# Reported arithmetic. It refuses only claims that rely on it without saying so.
_STATISTICS = {"grim", "sprite", "p_value"}
# Observations for the reader, never a refusal. Small fields look like citation rings.
_FLAGS = {"citation_ring", "power", "conflicts", "disagreements"}


def _audit(
    b: Bundle,
    receipts: Mapping[str, VerificationReceipt],
    digests: Mapping[str, str],
    codes: Findings,
) -> None:
    executable = b.metadata.track_class == "executable"
    corpus, graph = digests[ROOTS["corpus"]], digests[ROOTS["graph"]]
    lock = digests.get(LOCK, "")
    required = (
        {"baseline": {lock}, "hostile_mutants": {lock}}
        if executable
        else {
            "blind_grader_1": {corpus, graph},
            "blind_grader_2": {corpus, graph},
            "disagreements": {graph},
            "citations": {corpus},
        }
    )
    known = {*digests.values(), *receipts, *(s.sha256 for s in b.corpus.sources.values())}
    if b.harness:
        known.update((b.harness.environment_digest, *b.harness.dataset_digests))
    checks = b.audit.checks
    if required.keys() - checks.keys():
        codes.gap("A required check is missing.")
    for name, check in checks.items():
        kind = name.casefold().replace("-", "_")
        inputs = set(check.inputs)
        if not required.get(name, set[str]()) <= inputs or not inputs <= known:
            codes.gap("A check does not name the published files or data it was run on.")
        if check.result in (None, "skipped") or (
            check.result == "not_applicable" and (not check.reason or name in required)
        ):
            codes.gap("A check was skipped, or is not applicable without an accepted reason.")
        elif check.result == "lookup_failed":
            codes.gap("A lookup failed.", NO_LOOKUP if kind == "citations" else NOT_RUN)
        elif check.result in ("fail", "flag") and kind in _FLAGS:
            if not check.reason:
                codes.gap("A flag does not show what it is based on.")
        elif check.result == "flag":
            codes.gap("A check reports a flag where it needs a result.")
        elif check.result == "fail" and kind in _STATISTICS:
            if not check.affected_claims and not check.unaffected_reason:
                codes.add(UNSUPPORTED)
            for cid in check.affected_claims:
                claim = b.graph.claims.get(cid)
                if not claim or kind not in {
                    d.casefold().replace("-", "_") for d in claim.disclosures
                }:
                    codes.add(UNSUPPORTED)
        elif check.result == "fail":
            codes.add("PHANTOM_CITATION" if kind == "citations" else UNSUPPORTED)
    if executable:
        _harness_evidence(b, receipts, codes)
    # Claims about the world keep the empirical rules inside an executable bundle.
    graded = {
        cid: claim
        for cid, claim in b.graph.claims.items()
        if not executable or claim.tier not in ("executable", "computational")
    }
    if graded or not executable:
        _grading(b.audit, graded, codes)
        codes.gap(PRIVACY_GAP)
    if _sensitive(b):
        codes.add("SENSITIVE_CONTENT")
    _heldout(b, codes)


def _harness_evidence(
    b: Bundle, receipts: Mapping[str, VerificationReceipt], codes: Findings
) -> None:
    lock = b.harness
    baseline = receipts.get(b.audit.baseline_receipt_id or "")
    status = baseline_recomputation_status(
        has_lock=lock is not None,
        lock_baseline=lock.baseline_metric if lock is not None else None,
        patch_is_empty=lock is not None and lock.patch_sha256 == _sha(b""),
        has_baseline_receipt=baseline is not None,
        baseline_passed=baseline is not None and baseline.verdict == Verdict.PASS,
        baseline_metric=baseline.metric_value if baseline is not None else None,
        noise_floor=lock.noise_floor if lock is not None else 0.0,
    )
    if status == "gap":
        codes.gap("No signed run of the unmodified base reproduces the locked baseline.")
    elif status == "unsupported":
        codes.add(UNSUPPORTED)
    if not lock or not lock.hostile_mutants:
        # With mutants locked, a passing receipt is valid only with their signed rejections.
        # The baseline is one, so a bundle of null results still shows that the verifier bites.
        codes.gap("The harness lock names no hostile mutants.")


def _grading(audit: Audit, claims: Mapping[str, Claim], codes: Findings) -> None:
    graders = audit.graders
    if (
        len(graders) != 2
        or len({_fold(g.grader_id) for g in graders}) != 2
        or len({_fold(g.family) for g in graders}) != 2
        or any(g.judgements.keys() != claims.keys() for g in graders)
    ):
        codes.gap("Two graders from different families have not each graded every claim.")
        return
    actual: set[tuple[str, str]] = set()
    for cid, claim in claims.items():
        one, two = (g.judgements[cid] for g in graders)
        if one.tier != two.tier:
            actual.add((cid, "tier"))
        if one.certainty != two.certainty:
            actual.add((cid, "certainty"))
        if claim.tier not in (one.tier, two.tier):
            codes.add(OVERREACH)
        if claim.certainty is None:
            codes.gap("A claim states no certainty.")
        elif claim.certainty not in (one.certainty, two.certainty):
            codes.add(UNSUPPORTED)
    if {(d.claim_id, d.field) for d in audit.disagreements} != actual:
        codes.add(UNSUPPORTED)


def _strings(value: Any) -> Iterator[str]:
    """Every string in ``value``, including mapping keys."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key, child in cast(dict[str, Any], value).items():
            yield key
            yield from _strings(child)
    elif isinstance(value, list):
        for child in cast(list[Any], value):
            yield from _strings(child)


def _views(value: Any) -> list[str]:
    """Each string without invisible characters, as written and with its escapes decoded."""
    return [
        _visible(view)
        for text in _strings(value)
        for view in dict.fromkeys((text, normalize_for_detection(text)[0]))
    ]


# DerivedCoreProperties: Default_Ignorable_Code_Point outside Cf, plus
# Braille blank and non-whitespace Cc controls.
_INVISIBLE = re.compile(
    r"[\x00-\x08\x0e-\x1b\x7f-\x84\x86-\x9f\u034f\u115f-\u1160\u17b4-\u17b5"
    r"\u180b-\u180f\u2065\u2800\u3164\ufe00-\ufe0f\uffa0\ufff0-\ufff8\U000e0000-\U000e0fff]"
)


def _strip_invisible(text: str) -> str:
    text = _INVISIBLE.sub("", text)
    if text.isascii():
        return text
    return "".join(ch for ch in text if unicodedata.category(ch) != "Cf")


def _visible(text: str) -> str:
    return _strip_invisible(unicodedata.normalize("NFKC", _strip_invisible(text)))


def _fold(text: str) -> str:
    return " ".join(_visible(text).casefold().split())


_URL = re.compile(r"https?://[\w.~:/?#@!$&*+%=-]+")
_PATH = re.compile(
    r"/(?:home|Users|root|private|var|mnt|opt|etc|tmp)\b"
    r"|(?<![\w.~-])/(?:workspace|data|srv)\b|[A-Za-z]:\\+Users\\+"
)
_DOMAIN = re.compile(r"[\w-]{1,63}\.\w")

# These run on folded text: lower case, single spaces, no invisible characters.
_IDENTIFIER = re.compile(
    r"(?<![\w-])\d{3}-\d\d-\d{4}(?![\w-])"
    r"|(?<![\w.-])(?:\(\d{3}\) ?|\d{3}[.-])\d{3}[.-]\d{4}(?![\w-])"
    r"|\b(?:mrn|medical record (?:number|no))\W{0,4}\d{4}"
    r"|\b(?:dob|date of birth|born on)\W{0,4}\d"
    r"|\b(?:patient|participant)[_ -]?id\b"
    r"|\bpersonal[_ -]?(?:health|physiology)(?:[_ -]?(?:data|record))?[\"']? ?[:=]"
)
_VITAL = (
    r"(?<![a-z0-9])(?:heart[_ -]?rate|resting[_ -]?(?:hr|pulse)|blood[_ -]?(?:pressure|sugar|oxygen)"
    r"|glucose|spo2|hrv|bmi|cortisol|testosterone|slept|sleep[_ -]?(?:score|stage|duration))"
    r"(?![a-z0-9])"
)
_HEALTH = re.compile(_VITAL + r"|\bdiagnosed\b|\bweight\b.{0,3}\d+(?:\.\d+)? ?(?:kg|lbs?)\b")
_SIGNAL = re.compile(r"\b(?:eeg|ecg|ekg)\b")
_MEASURED = re.compile(
    _VITAL + r"[^.;]{0,40}?\d|\d ?(?:bpm|mmhg|mg/dl|mmol/l)\b"
    r"|\bweight\b.{0,3}\d+(?:\.\d+)? ?(?:kg|lbs?)\b"
)
_FIRST_PERSON = re.compile(r"\b(?:my|mine|myself|i (?:am|was|had|slept))\b")
_NUMBERED = re.compile(r"\b(?:patient|participant|subject|volunteer)[ _#-]{0,3}\d")
_ONE_PERSON = re.compile(r"\b(?:patient|participant|volunteer)\b")
_GROUP = re.compile(
    r"\b(?:mean|average|median|pooled|participants|patients|subjects|volunteers|adults|people|mice|rats|animals"
    r"|cohorts?|trials?|meta-analysis|groups?|population|confidence interval|n ?= ?\d)\b"
)


def _personal(text: str, published: bool) -> bool:
    """Recognize one person's record. Group results are allowed, a bare reading is not.

    A published source may state its cohort anywhere in the text. Other text must do so in
    the same sentence. This finds common forms only and never shows that none are present.
    """
    text = _fold(text)
    if _IDENTIFIER.search(text):
        return True
    group = published and _GROUP.search(text)
    for sentence in re.split(r"(?<=[.!?;]) ", text):
        measured = _MEASURED.search(sentence)
        if not measured and not _HEALTH.search(sentence):
            if _SIGNAL.search(sentence) and _NUMBERED.search(sentence):
                return True
            continue
        if _FIRST_PERSON.search(sentence) or _NUMBERED.search(sentence):
            return True
        if not (group or _GROUP.search(sentence)) and (measured or _ONE_PERSON.search(sentence)):
            return True
    return False


def _email(text: str) -> bool:
    """Look around each ``@`` only, so the scan stays linear."""
    for at in re.finditer("@", text):
        i = at.start()
        if not i or not (text[i - 1].isalnum() or text[i - 1] in "_.+-"):
            continue
        domain = _DOMAIN.match(text, i + 1)
        if domain and not re.search(r"(?<![\w.+-])git\Z", text[max(0, i - 4) : i]):
            return True
    return False


class _EscapeDepthExceeded(ValueError):
    pass


def _decoded_visible(text: str) -> str:
    decoded, too_deep = normalize_for_detection(text)
    if too_deep:
        raise _EscapeDepthExceeded
    return _visible(decoded)


def _visible_object(value: object, depth: int = 0) -> object:
    if depth > 64:
        raise ValueError("Bundle exceeds scan depth")
    if isinstance(value, str):
        return _decoded_visible(value)
    if isinstance(value, list):
        return [_visible_object(item, depth + 1) for item in cast(list[object], value)]
    if isinstance(value, dict):
        items = [
            (_decoded_visible(str(key)), _visible_object(child, depth + 1))
            for key, child in cast(dict[object, object], value).items()
        ]
        normalized = dict(items)
        # Never let a normalized key collision hide an earlier value.
        if len(normalized) != len(items):
            return [{key: child} for key, child in items]
        return normalized
    return value


def _sensitive(b: Bundle) -> bool:
    data = b.model_dump(mode="json")
    try:
        if detect_in_object(data) or detect_in_object(_visible_object(data)):
            return True
    except _EscapeDepthExceeded:
        return True
    if any(
        detect_credential(text) or _email(text) or _PATH.search(_URL.sub(" ", text))
        for text in _views(data)
    ):
        return True
    # There is no consent trust root in v0.1, so self-asserted consent never helps.
    # Quotes are checked against their source, so they are read there with their context.
    literature = [source.pop("text") for source in data["corpus"]["sources"].values()]
    for claim in data["graph"]["claims"].values():
        for edge in claim["evidence"]:
            edge.pop("quote", None)
    return any(_personal(text, True) for text in _views(literature)) or any(
        _personal(text, False) for text in _views(data)
    )


def _heldout(b: Bundle, codes: Findings) -> None:
    heldout, audit = b.metadata.heldout, b.audit
    has_sealed_meta = bool(heldout.sealed_runs or audit.sealed_ids or audit.sealed_digests)
    if heldout.status != "sealed":
        for issue in heldout_blinding_issues(
            status=heldout.status,
            sealed_runs=heldout.sealed_runs,
            has_split_digest=bool(heldout.split_sha256),
            all_surfaces_present=False,
            searchable_items_ok=False,
            leak_detected=False,
            has_sealed_metadata=has_sealed_meta,
        ):
            codes.add(issue)
        return
    all_surfaces = all(
        any(_fold(text) for text in surface)
        for surface in (audit.prompts, audit.traces, audit.dev_data)
    )
    # A digest can match an exact item, but cannot rule out one inside a longer text.
    items = {_fold(item) for item in audit.sealed_ids}
    readable = {_sha(item.encode()) for item in audit.sealed_ids}
    searchable = bool(items) and "" not in items and set(audit.sealed_digests) <= readable
    data = b.model_dump(mode="json")
    data["audit"].pop("sealed_ids")
    data["audit"].pop("sealed_digests")
    views = _views(data)
    text = "\n".join(map(_fold, views))
    leak = any(item in text for item in (items | set(audit.sealed_digests)) - {""}) or _digest_leak(
        views, set(audit.sealed_digests)
    )
    gap_messages = {
        "no_sealed_runs": "No sealed run is recorded.",
        "no_split_digest": "The sealed split has no digest.",
        "missing_surfaces": "Prompts, traces and development data are not all present to check.",
        "unsearchable_sealed_items": "Some sealed items are not given in a form that can be searched for.",
    }
    for issue in heldout_blinding_issues(
        status=heldout.status,
        sealed_runs=heldout.sealed_runs,
        has_split_digest=bool(heldout.split_sha256),
        all_surfaces_present=all_surfaces,
        searchable_items_ok=searchable,
        leak_detected=leak,
        has_sealed_metadata=has_sealed_meta,
    ):
        if issue == "HELDOUT_LEAK":
            codes.add("HELDOUT_LEAK")
        else:
            codes.gap(gap_messages[issue])


def _digest_leak(texts: Collection[str], digests: set[str]) -> bool:
    if not digests:
        return False
    parts = {
        part
        for text in texts
        for part in (
            text,
            *text.splitlines(),
            *re.findall(r"[\w-]+", text),
            *text.split(),
            *re.split(r"[\s\"'`<>{}()\[\],;=]+", text),
        )
    }
    return any(
        _sha(candidate.encode()) in digests
        for part in parts
        for bare in (part, part.strip(), part.strip(string.punctuation + string.whitespace))
        for candidate in (bare, bare.casefold())
    )


def _resolved(c: Corpus, edge: Citation, claim: Claim) -> bool:
    """A conflict is resolved by lower certainty, or by another cited study that explains it."""
    if edge.certainty and claim.certainty and _RANK[edge.certainty] < _RANK[claim.certainty]:
        return True
    against, by = c.sources.get(edge.source_id), None
    if edge.resolution:
        for other in claim.evidence:
            if (
                isinstance(other, Citation)
                and other.source_id == edge.resolution.source_id
                and other.contradicts != edge.contradicts
            ):
                by = c.sources.get(other.source_id)
    return bool(
        against
        and by
        and not by.retracted
        and by.tier in _ALLOWED[claim.tier]
        and _fold(against.study_id) != _fold(by.study_id)
    )


def _citation(c: Corpus, edge: Citation, claim: Claim, codes: Findings) -> None:
    sid = edge.source_id
    s = c.sources.get(sid)
    if sid in c.lookup_failed:
        codes.gap("A lookup failed.", NO_LOOKUP)
    if sid in c.registry and s and c.registry[sid] != s.title:
        codes.add("PHANTOM_CITATION")
    if (
        not s
        or (sid not in c.lookup_failed and c.registry.get(sid) != s.title)
        or _sha(s.text.encode()) != s.sha256
        or not s.text.startswith(edge.quote, edge.offset)
    ):
        codes.add("PHANTOM_CITATION")
        return
    if s.retracted and sid not in claim.disclosures:
        codes.add("RETRACTED_SUPPORT")
    if (
        claim.status != "frontier"
        and edge.contradicts != (claim.status == "refuted")
        and not _resolved(c, edge, claim)
    ):
        codes.add(UNSUPPORTED)


def _report_line(line: str, claims: Collection[str]) -> bool:
    line = line.strip()
    if not line:
        return True
    if line[-1] in ".!?":
        line = line[:-1]
    body, _, suffix = line.rpartition("[")
    return bool(
        body
        and body[-1].isspace()
        and suffix.endswith("]")
        and suffix[:-1] in claims
        and not re.search(r"[.!?]\s|\[[\w.:-]+\]", body.rstrip())
    )


def _tiers(b: Bundle, claim: Claim, codes: Findings) -> None:
    """Evidence of a fitting kind must back the claim. Other kinds may only accompany it."""
    kinds: set[str] = set()
    studies: dict[str, str] = {}
    for edge in claim.evidence:
        if isinstance(edge, Measurement):
            kinds.add("measurement")
        elif isinstance(edge, Recomputed):
            kinds.add("recomputation")
        elif source := b.corpus.sources.get(edge.source_id):
            if claim.status != "frontier" and edge.contradicts != (claim.status == "refuted"):
                continue
            kinds.add(source.tier)
            if source.tier in _ALLOWED[claim.tier] and not source.retracted:
                studies[_fold(source.study_id)] = source.sha256
    if not kinds:
        codes.add(UNSUPPORTED)
    elif not kinds & _ALLOWED[claim.tier]:
        codes.add(OVERREACH)
    # One text under two study IDs is still one study.
    if claim.status == "consensus" and len(set(studies.values())) < 2:
        codes.add(UNSUPPORTED)


def _claims(
    b: Bundle,
    receipts: Mapping[str, VerificationReceipt],
    quorum_audit: QuorumAudit | None,
    codes: Findings,
) -> None:
    # The audit sees every receipt, cited or not, so dissent cannot be left out of a claim.
    quorum: Mapping[str, str] = quorum_audit(b.receipts) if quorum_audit else {}
    for sid, source in b.corpus.sources.items():
        if sid in b.corpus.lookup_failed:
            codes.gap("A lookup failed.", NO_LOOKUP)
        if _sha(source.text.encode()) != source.sha256 or (
            (sid in b.corpus.registry or sid not in b.corpus.lookup_failed)
            and b.corpus.registry.get(sid) != source.title
        ):
            codes.add("PHANTOM_CITATION")
    for line in b.report.splitlines():
        if not _report_line(line, b.graph.claims):
            codes.add(UNSUPPORTED)
    for claim in b.graph.claims.values():
        runs: set[str | None] = set()
        cited: set[str] = set()
        _tiers(b, claim, codes)
        if (
            not claim.evidence
            or (claim.status == "frontier" and not claim.prediction)
            or (claim.comparative and (claim.matched_blocks < 2 or not claim.analysis_unit))
        ):
            codes.add(UNSUPPORTED)
        for edge in claim.evidence:
            if isinstance(edge, Citation):
                _citation(b.corpus, edge, claim, codes)
            elif isinstance(edge, Recomputed):
                if not b.harness or edge.recomputation_id not in b.harness.recomputations:
                    codes.add(UNSUPPORTED)
            else:
                cited.add(edge.receipt_id)
                r = receipts.get(edge.receipt_id)
                if not r:
                    codes.add(FORGED)
                    continue
                if not (claim.status == "frontier" and r.verdict == Verdict.FAIL) and r.verdict != (
                    Verdict.FAIL if claim.status == "refuted" else Verdict.PASS
                ):
                    codes.add(UNSUPPORTED)
                if r.receipt_id != b.audit.baseline_receipt_id:
                    runs.add(r.run_id)
        if (cited or claim.tier == "executable") and (
            not b.harness or len(runs) < b.harness.replicate_count
        ):
            codes.add(UNSUPPORTED)
        if claim.status == "independently_replicated":
            verdicts = {quorum.get(rid, NO_QUORUM) for rid in cited}
            q_status = quorum_claim_status(verdicts, has_audit=quorum_audit is not None)
            if q_status == "unsupported":
                codes.add(UNSUPPORTED)
            elif q_status == "missing_audit":
                codes.gap("No reader-supplied Witness registry confirms the quorum.", NO_QUORUM)
            elif q_status == "incomplete":
                codes.gap("The quorum audit does not confirm every cited receipt.", NO_QUORUM)


def _key_values(pins: Collection[str]) -> Collection[str]:
    if isinstance(pins, str):
        return [pins]
    if isinstance(pins, Mapping):
        return cast(Mapping[str, str], pins).values()
    return pins


def _verify(
    fd: int,
    publishers: Collection[str],
    witnesses: Collection[str],
    codes: Findings,
    quorum_audit: QuorumAudit | None,
) -> None:
    try:
        raw = _read(fd, MANIFEST)
    except FileNotFoundError:
        codes.update((INVALID, MISMATCH))
        return
    try:
        obj = parse(raw)
        m = Manifest.model_validate(obj)
        sig = m.signature
        obj.pop("signature")
        if raw != encode(m.model_dump(by_alias=True)) or not ed25519.verify(
            bytes.fromhex(sig.public_key_hex),
            SIGN_DOMAIN + encode(obj),
            bytes.fromhex(sig.signature_hex),
        ):
            codes.add(INVALID)
        obj.pop("publication_id")
        if m.publication_id != _sha(ID_DOMAIN + encode(obj)):
            codes.add(INVALID)
    except ERRORS:
        codes.add(INVALID)
        return
    if INVALID in codes:
        return
    if sig.public_key_hex not in publishers:
        codes.add("UNTRUSTED_PUBLISHER")
        return
    witness_keys = _key_values(witnesses)
    if not keys_disjoint(set(publishers) | {sig.public_key_hex}, witness_keys):
        codes.add(FORGED)
    files = _load(fd, m)
    obj.pop("files")
    components: dict[str, Any] = {
        key: parse(files[name]) if key != "report" else files[name].decode()
        for key, name in ROOTS.items()
    }
    receipts: list[VerificationReceipt] = []
    for name, data in files.items():
        if name.startswith(RECEIPTS + "/"):
            try:
                receipt = VerificationReceipt.model_validate(parse(data))
                if name != f"{RECEIPTS}/{receipt.receipt_id}.json":
                    codes.add(FORGED)
                receipts.append(receipt)
            except ERRORS:
                codes.add(FORGED)
    b = Bundle.model_validate(
        dict(
            metadata=obj,
            **components,
            harness=parse(files[LOCK]) if LOCK in files else None,
            receipts=receipts,
        )
    )
    digests = {name: _sha(data) for name, data in files.items() if name != ROOTS["audit"]}
    pins = [witnesses] if isinstance(witnesses, str) else witnesses
    valid = _receipts(b, pins, codes)
    _ledger(b, codes)
    _audit(b, valid, digests, codes)
    _claims(b, valid, quorum_audit, codes)


def verify_srps_bundle(
    path: Path,
    *,
    trusted_publisher_keys: Collection[str],
    trusted_witness_keys: Collection[str],
    quorum_audit: QuorumAudit | None = None,
) -> Result:
    codes = Findings()
    try:
        with _directory(path) as fd:
            try:
                publishers = {k.strip().lower() for k in _key_values(trusted_publisher_keys)}
                _verify(fd, publishers, trusted_witness_keys, codes, quorum_audit)
            except ERRORS:
                codes.add(MISMATCH)
    except (FileNotFoundError, ValueError):
        return Result(verdict="UNUSABLE", codes=[])
    except ERRORS:
        codes.add(MISMATCH)
    return _result(codes)
