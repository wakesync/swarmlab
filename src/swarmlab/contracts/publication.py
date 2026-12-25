"""SRPS v0.1. Offline checks validate pinned records, not scientific truth.

Build input is JSON matching Bundle. Report grammar is deliberately conservative:
each nonblank line is an assertion ending in [claim_id], with one sentence per line.
"""

import json
import os
import re
import secrets
import shlex
import shutil
import stat
import unicodedata
from collections import Counter
from collections.abc import Collection, Generator, Mapping
from contextlib import contextmanager
from datetime import datetime
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from typing import Annotated, Any, Literal, Never, cast

from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt, PositiveInt, field_validator

from . import ed25519
from .atomic import atomic_place_new
from .hashing import canonical_json_bytes as encode
from .hashing import compute_receipt_id
from .models import (
    EvidenceLevel,
    Verdict,
    VerificationReceipt,
    hostile_set_digest,
    verify_receipt_signature,
)
from .secret_guard import detect_in_object, normalize_for_detection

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
    "executable": _COMPUTE,
    "computational": _COMPUTE,
    "human_effect": _HUMAN,
    "observational": _HUMAN,
    "rct": {"rct"},
    "meta_analysis": {"meta_analysis"},
    "animal": {"animal"},
    "mechanistic": {"mechanistic"},
    "empirical": _HUMAN | {"animal", "mechanistic", "empirical"},
}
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


class Citation(Record):
    source_id: Text
    quote: Text
    offset: NonNegativeInt
    contradicts: bool = False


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
    result: Literal["pass", "fail", "not_applicable", "skipped", "lookup_failed"] | None = None
    unaffected_reason: Text | None = None
    reason: Text | None = None
    affected_claims: list[Identifier] = Field(default_factory=list)


class Audit(Record):
    checks: dict[Identifier, Check]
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
    noise_floor: float = Field(ge=0)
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
                "# " + result.verdict + "\n" + "".join("- " + c + "\n" for c in result.codes)
            ).encode(),
        },
    )


def _sha(data: bytes) -> str:
    return sha256(data).hexdigest()


def _index(files: dict[str, bytes]) -> dict[str, dict[str, Any]]:
    return {name: {"bytes": len(raw), "sha256": _sha(raw)} for name, raw in files.items()}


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
    files = {name: encode(obj[key]) for key, name in ROOTS.items()}
    files["report.md"] = bundle.report.encode()
    if bundle.harness:
        files[LOCK] = encode(obj["harness"])
    key = ed25519.keypair_from_seed(publisher_seed)
    for r in bundle.receipts:
        name = f"{RECEIPTS}/{r.receipt_id}.json"
        if (
            not re.fullmatch("[a-f0-9]{64}", r.receipt_id)
            or name in files
            or r.signer_pubkey_hex == key.public_key_hex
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


INCOMPLETE = {"CHECK_NOT_RUN", "CITATION_LOOKUP_FAILED", "QUORUM_INCOMPLETE"}
FORGED = "RECEIPT_UNSIGNED_OR_FORGED"
UNSUPPORTED = "UNSUPPORTED_CLAIM"
MISMATCH = "FILE_SET_MISMATCH"
INVALID = "MANIFEST_SIGNATURE_INVALID"
ERRORS = (ValueError, TypeError, OverflowError, RecursionError, OSError, KeyError)


def _result(codes: set[str]) -> Result:
    return Result(
        verdict="REFUSED" if codes - INCOMPLETE else "INCOMPLETE" if codes else "VALID",
        codes=sorted(codes),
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


def _receipts(b: Bundle, pins: Collection[str], codes: set[str]) -> dict[str, VerificationReceipt]:
    lock = b.harness
    valid: dict[str, VerificationReceipt] = {}
    accounted = {e.evidence for e in b.ledger.episodes.values()}
    accounted.update(
        edge.receipt_id
        for claim in b.graph.claims.values()
        if claim.status in ("refuted", "frontier")
        for edge in claim.evidence
        if isinstance(edge, Measurement)
    )
    for r in b.receipts:
        if (
            r.security_acceptance is not True
            or r.sandbox_kind == "local_process"
            or not verify_receipt_signature(r, trusted_pubkeys=pins, require_signed=True)
            or compute_receipt_id(r) != r.receipt_id
        ):
            codes.add(FORGED)
            continue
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
            lock.patch_sha256,
            _sha(shlex.join(lock.verifier_command).encode()),
            lock.environment_digest,
            hostile_set_digest(lock.hostile_mutants) if lock.hostile_mutants else None,
        ):
            codes.add("RECEIPT_BINDING_MISMATCH")
        if r.verdict == Verdict.FAIL and r.receipt_id not in accounted:
            codes.add("DEAD_ENDS_UNACCOUNTED")
        valid[r.receipt_id] = r
    return valid


def _ledger(b: Bundle, codes: set[str]) -> None:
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
        codes.add("DEAD_ENDS_UNACCOUNTED")
    if b.metadata.track_class == "empirical":
        if (
            Counter(ldg.screened) != Counter([*ldg.included, *ldg.excluded])
            or set(ldg.included) != set(b.corpus.sources)
            or len(set(ldg.screened)) != len(ldg.screened)
        ):
            codes.add("DEAD_ENDS_UNACCOUNTED")
        if not all((b.corpus.search_strategy, b.corpus.search_date, b.corpus.exclusion_rules)):
            codes.add("CHECK_NOT_RUN")
        if len({s.study_id for s in b.corpus.sources.values()}) != len(ldg.included):
            codes.add(UNSUPPORTED)


def _audit(b: Bundle, codes: set[str]) -> None:
    required = (
        {"baseline", "hostile_mutants"}
        if b.metadata.track_class == "executable"
        else {"blind_grader_1", "blind_grader_2", "disagreements", "citations"}
    )
    checks = b.audit.checks
    if required - checks.keys():
        codes.add("CHECK_NOT_RUN")
    for name, check in checks.items():
        if check.result in (None, "skipped") or (
            check.result == "not_applicable" and (not check.reason or name in required)
        ):
            codes.add("CHECK_NOT_RUN")
        if check.result == "lookup_failed":
            codes.add("CITATION_LOOKUP_FAILED" if name == "citations" else "CHECK_NOT_RUN")
        if check.result == "fail":
            if name in ("grim", "p_value"):
                if not check.affected_claims and not check.unaffected_reason:
                    codes.add(UNSUPPORTED)
                for cid in check.affected_claims:
                    if cid not in b.graph.claims or name not in b.graph.claims[cid].disclosures:
                        codes.add(UNSUPPORTED)
            elif name == "citations":
                codes.add("PHANTOM_CITATION")
            else:
                codes.add(UNSUPPORTED)
    data = b.model_dump(mode="json")
    text, _ = normalize_for_detection(json.dumps(data, ensure_ascii=False))
    if (
        detect_in_object(data)
        or re.search(
            r"/(?:home|Users|root|private|var|mnt|opt|etc|tmp)\b|[A-Za-z]:\\+Users\\+|\b[\w.+-]+@[\w.-]+\.\w+",
            text,
        )
        or (
            # No consent trust root in v0.1. Never accept self-asserted consent.
            re.search(
                r"personal[_ -]?(?:health|physiology)|heart[_ -]?rate|blood[_ -]?pressure|\bhrv\b|patient[_ -]?id",
                text,
                re.I,
            )
        )
    ):
        codes.add("SENSITIVE_CONTENT")
    if b.metadata.heldout.status != "sealed" and (
        b.metadata.heldout.sealed_runs or b.audit.sealed_ids or b.audit.sealed_digests
    ):
        codes.add("HELDOUT_LEAK")
    if b.metadata.heldout.status == "sealed":
        if not any(
            _visible(x).strip() for x in (*b.audit.prompts, *b.audit.traces, *b.audit.dev_data)
        ):
            codes.add("CHECK_NOT_RUN")
        items = b.audit.sealed_ids + b.audit.sealed_digests
        if not items or not b.metadata.heldout.split_sha256:
            codes.add("CHECK_NOT_RUN")
        data["audit"].pop("sealed_ids")
        data["audit"].pop("sealed_digests")
        visible = _visible(json.dumps(data, ensure_ascii=False)).casefold()
        if any(
            _visible(json.dumps(item, ensure_ascii=False)[1:-1]).casefold() in visible
            for item in items
        ):
            codes.add("HELDOUT_LEAK")
        digests = set(b.audit.sealed_digests)
        if digests and _digest_leak(data, digests):
            codes.add("HELDOUT_LEAK")


def _visible(text: str) -> str:
    return "".join(
        ch for ch in unicodedata.normalize("NFKC", text) if unicodedata.category(ch) != "Cf"
    )


def _digest_leak(value: Any, digests: set[str]) -> bool:
    if isinstance(value, dict):
        return any(_digest_leak(v, digests) for v in cast(dict[str, Any], value).values())
    if isinstance(value, list):
        return any(_digest_leak(v, digests) for v in cast(list[Any], value))
    if not isinstance(value, str):
        return False
    text = _visible(value)
    return any(
        _sha(candidate.encode()) in digests
        for part in (text, *text.splitlines(), *re.findall(r"[\w-]+", text), *text.split())
        for candidate in (part, part.strip(), part.casefold())
    )


def _citation(c: Corpus, edge: Citation, claim: Claim, codes: set[str]) -> None:
    sid = edge.source_id
    s = c.sources.get(sid)
    if sid in c.lookup_failed:
        codes.add("CITATION_LOOKUP_FAILED")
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
    if claim.status != "frontier" and edge.contradicts != (claim.status == "refuted"):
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


def _claims(
    b: Bundle,
    receipts: dict[str, VerificationReceipt],
    codes: set[str],
    registry: Mapping[str, str],
) -> None:
    for sid, source in b.corpus.sources.items():
        if sid in b.corpus.lookup_failed:
            codes.add("CITATION_LOOKUP_FAILED")
        if _sha(source.text.encode()) != source.sha256 or (
            (sid in b.corpus.registry or sid not in b.corpus.lookup_failed)
            and b.corpus.registry.get(sid) != source.title
        ):
            codes.add("PHANTOM_CITATION")
    for line in b.report.splitlines():
        if not _report_line(line, b.graph.claims):
            codes.add(UNSUPPORTED)
    for claim in b.graph.claims.values():
        hosts: set[str] = set()
        keys: set[str] = set()
        runs: set[str] = set()
        nonces: set[str] = set()
        independent = claim.status == "independently_replicated"
        if (
            not claim.evidence
            or (claim.status == "frontier" and not claim.prediction)
            or (claim.comparative and (claim.matched_blocks < 2 or not claim.analysis_unit))
        ):
            codes.add(UNSUPPORTED)
        for edge in claim.evidence:
            if isinstance(edge, Citation):
                source = b.corpus.sources.get(edge.source_id)
                kind = source.tier if source else None
            else:
                kind = "measurement" if isinstance(edge, Measurement) else "recomputation"
                if b.metadata.track_class == "empirical":
                    codes.add("TIER_OVERREACH")
            if kind and kind not in _ALLOWED[claim.tier]:
                codes.add("TIER_OVERREACH")
            if isinstance(edge, Citation):
                _citation(b.corpus, edge, claim, codes)
            elif isinstance(edge, Recomputed):
                if not b.harness or edge.recomputation_id not in b.harness.recomputations:
                    codes.add(UNSUPPORTED)
            else:
                r = receipts.get(edge.receipt_id)
                if not r:
                    codes.add(FORGED)
                    continue
                if not (claim.status == "frontier" and r.verdict == Verdict.FAIL) and r.verdict != (
                    Verdict.FAIL if claim.status == "refuted" else Verdict.PASS
                ):
                    codes.add(UNSUPPORTED)
                key = (r.signer_pubkey_hex or "").lower()
                host = registry.get(key, registry.get(r.daemon_id or "", "")).strip().casefold()
                if host:
                    hosts.add(host)
                keys.add(key)
                if independent and (
                    r.evidence_level != EvidenceLevel.VERIFIED_ORACLE
                    or r.run_id in runs
                    or r.request_nonce in nonces
                ):
                    codes.add("QUORUM_INCOMPLETE")
                runs.add(r.run_id or "")
                nonces.add(r.request_nonce or "")
        if b.metadata.track_class == "executable" and (
            not b.harness or len(runs) < b.harness.replicate_count
        ):
            codes.add(UNSUPPORTED)
        if independent and min(len(hosts), len(keys), len(runs), len(nonces)) < 2:
            codes.add("QUORUM_INCOMPLETE")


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
    codes: set[str],
    registry: Mapping[str, str],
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
    if (set(publishers) | {sig.public_key_hex}) & {k.strip().lower() for k in witness_keys}:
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
    if b.metadata.track_class == "executable" and (not b.harness or not b.harness.hostile_mutants):
        codes.add("CHECK_NOT_RUN")
    _ledger(b, codes)
    _audit(b, codes)
    _claims(b, _receipts(b, witnesses, codes), codes, registry)


def verify_srps_bundle(
    path: Path,
    *,
    trusted_publisher_keys: Collection[str],
    trusted_witness_keys: Collection[str],
    witness_host_registry: Mapping[str, str] | None = None,
) -> Result:
    codes: set[str] = set()
    try:
        with _directory(path) as fd:
            try:
                publishers = {k.strip().lower() for k in _key_values(trusted_publisher_keys)}
                _verify(fd, publishers, trusted_witness_keys, codes, witness_host_registry or {})
            except ERRORS:
                codes.add(MISMATCH)
    except (FileNotFoundError, ValueError):
        return Result(verdict="UNUSABLE", codes=[])
    except ERRORS:
        codes.add(MISMATCH)
    return _result(codes)
