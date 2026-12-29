"""SRPS v0.1 offline structural verification, not a judgment of scientific truth.

Sign SIGNATURE_DOMAIN + canonical_json_bytes(manifest without signature_hex). files maps basenames
 to {sha256, size_bytes}; optional models is a list of checkpoint names. JSON
components are arrays of records. Hybrid claims require track_class (empirical
or executable); acknowledged_source_ids enumerates addressed contradictions.
Receipt relevance is asserted by the publisher, not inferred from prose.
"""

import ctypes
import errno
import hashlib
import json
import os
import re
import secrets
import stat
from collections.abc import Generator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

from swarmlab.contracts import (
    EvidenceLevel,
    Verdict,
    VerificationReceipt,
    canonical_json_bytes,
    compute_receipt_id,
)
from swarmlab.contracts.ed25519 import verify
from swarmlab.contracts.models import verify_receipt_signature
from swarmlab.contracts.open_weight import open_identity
from swarmlab.contracts.secret_guard import detect_in_object
from swarmlab.core.srps_harness_rsi import (
    file_bound,
    keys_disjoint,
    verify_evidence_tier_ceiling,
    verify_supported_claim_rules,
)

type Obj = dict[str, Any]
SIGNATURE_DOMAIN = b"swarmlab.research_pub.v1\n"
MANIFEST = "publication_manifest.json"
WITNESS = "witness_receipts.json"
REQUIRED = frozenset(
    (
        "corpus_manifest.json",
        "claim_graph.json",
        "anti_slop_audit.json",
        "dead_end_ledger.json",
        "report.md",
    )
)
LIMIT = 4 * 1024 * 1024
# Conservative cross-track order: code alone cannot establish clinical evidence.
TIERS = [
    "primary_code",
    "computational_benchmark",
    "mechanistic",
    "animal",
    "observational",
    "rct",
    "meta_analysis",
]
DIR = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW


class _Invalid(ValueError):
    pass


def _require(ok: object, code: str = "invalid_record") -> None:
    if not ok:
        raise _Invalid(code)


@contextmanager
def _directory(path: Path) -> Generator[int, None, None]:
    _require(".." not in path.parts, "unsafe_path")
    fd = os.open(path.anchor or ".", DIR)
    try:
        for part in path.parts[bool(path.anchor) :]:
            child = os.open(part, DIR, dir_fd=fd)
            os.close(fd)
            fd = child
        yield fd
    finally:
        os.close(fd)


def _read(fd: int, name: str) -> bytes:
    file = os.open(name, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW, dir_fd=fd)
    try:
        info = os.fstat(file)
        _require(stat.S_ISREG(info.st_mode) and info.st_size <= LIMIT, "unsafe_file")
        with os.fdopen(file, "rb", closefd=False) as stream:
            raw = stream.read(LIMIT + 1)
        _require(len(raw) == info.st_size, "unstable_file")
        return raw
    finally:
        os.close(file)


def _pairs(items: list[tuple[str, Any]]) -> Obj:
    obj = dict(items)
    _require(len(obj) == len(items), "duplicate_key")
    return obj


def _decode(raw: bytes, report: bool = False) -> Any:
    text = raw.decode("utf8")
    value = text if report else json.loads(text, object_pairs_hook=_pairs)
    json.dumps(value, allow_nan=False, ensure_ascii=False).encode()
    _require(detect_in_object(value) is None, "credential_detected")
    return value


def _fields(row: Obj, required: str, optional: str = "") -> None:
    keys = set(required.split())
    _require(
        type(row) is dict and keys <= row.keys() <= keys.union(optional.split()), "invalid_fields"
    )


def _text(value: Any) -> str:
    _require(type(value) is str and value.strip() and "\x00" not in value, "invalid_text")
    return value


def _strings(values: Any) -> set[str]:
    _require(type(values) is list)
    result = {_text(v) for v in values}
    _require(len(result) == len(values), "duplicate_reference")
    return result


def _utc(value: Any) -> None:
    _require(
        re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d{1,6})?(?:Z|\+00:00)", _text(value)),
        "invalid_timestamp",
    )
    datetime.fromisoformat(value)


def _index(data: Any, key: str) -> dict[str, Obj]:
    _require(type(data) is list)
    rows: dict[str, Obj] = {}
    for row in data:
        _require(type(row) is dict)
        ident = _text(row[key])
        _require(ident not in rows, "duplicate_id")
        rows[ident] = row
    return rows


def _manifest(m: Obj, pin: bytes, open_only: bool) -> Obj:
    _fields(
        m,
        "schema publication_id topic track_class created_at_utc publisher_id publisher_pubkey_hex signature_hex files",
        "models",
    )
    _require(
        m["schema"] == "swarmlab.research_pub.v1"
        and m["track_class"] in ("empirical", "hybrid", "executable")
    )
    signature = m.pop("signature_hex")
    _require(
        len(pin) == 32
        and m["publisher_pubkey_hex"] == pin.hex()
        and re.fullmatch("[0-9a-f]{128}", signature)
        and verify(pin, SIGNATURE_DOMAIN + canonical_json_bytes(m), bytes.fromhex(signature)),
        "invalid_signature",
    )
    for key in ("publication_id", "topic", "publisher_id"):
        _text(m[key])
    _utc(m["created_at_utc"])
    models = _strings(m.get("models", []))
    if open_only:
        _require(models and all(open_identity(x) for x in models), "model_policy")
    files: Obj = m["files"]
    _require(
        type(files) is dict and REQUIRED <= files.keys() <= REQUIRED.union({WITNESS}),
        "invalid_layout",
    )
    for spec in files.values():
        _fields(spec, "sha256 size_bytes")
        _require(
            type(spec["size_bytes"]) is int
            and 0 <= spec["size_bytes"] <= LIMIT
            and re.fullmatch("[a-f0-9]{64}", _text(spec["sha256"])),
            "invalid_layout",
        )
    return files


def _sources(data: Obj) -> dict[str, Obj]:
    sources = _index(data["corpus_manifest.json"], "source_id")
    audits = _index(data["anti_slop_audit.json"], "source_id")
    _require(sources and sources.keys() == audits.keys(), "audit_coverage")
    for field in ("canonical_locator", "content_sha256"):
        _require(
            len({_text(s[field]) for s in sources.values()}) == len(sources), "duplicate_source"
        )
    for ident, s in sources.items():
        _fields(
            s,
            "source_id source_kind canonical_locator content_sha256 retrieved_at_utc evidence_tier",
        )
        _utc(s["retrieved_at_utc"])
        _require(
            re.fullmatch("[a-f0-9]{64}", s["content_sha256"])
            and s["source_kind"]
            in ["paper", "preprint", "journal", "blog", "post", "dataset", "code_repo"]
            and s["evidence_tier"] in TIERS,
            "invalid_source",
        )
        a = audits[ident]
        _fields(
            a,
            "source_id phantom_citations_found stat_inconsistency_flags ablation_present replication_status slop_verdict",
        )
        flags = _strings(a["stat_inconsistency_flags"])
        count = a["phantom_citations_found"]
        _require(
            type(count) is int
            and count >= 0
            and type(a["ablation_present"]) is bool
            and a["replication_status"]
            in ("replicated", "failed_replication", "not_applicable", "unverified")
            and a["slop_verdict"] in ("pass", "warn", "reject"),
            "invalid_audit",
        )
        if count or flags:
            _require(a["slop_verdict"] == "reject", "invalid_audit")
        if a["replication_status"] == "failed_replication":
            _require(a["slop_verdict"] != "pass", "invalid_audit")
    return sources


def _receipts(data: Obj, keys: tuple[bytes, ...], publisher_key: bytes) -> dict[str, bool]:
    pins = tuple(k.hex() for k in keys)
    _require(keys_disjoint((publisher_key.hex(),), pins), "invalid_receipt")
    rows = _index(data.get(WITNESS, []), "receipt_id")
    _require(len(rows) <= 256, "receipt_limit")
    seen: set[tuple[str, str | None]] = set()
    eligible: dict[str, bool] = {}
    for ident, row in rows.items():
        r = VerificationReceipt.model_validate_json(canonical_json_bytes(row), strict=True)
        _require(
            pins
            and r.verdict is Verdict.PASS
            and r.security_acceptance is True
            and compute_receipt_id(r) == ident
            and verify_receipt_signature(r, trusted_pubkeys=pins, require_signed=True),
            "invalid_receipt",
        )
        for run in (r, *(r.hostile_attestations or ())):
            for key in (
                ("signature", run.signature_hex),
                ("nonce", run.request_nonce),
                ("run", run.run_id),
            ):
                _require(key not in seen, "duplicate_execution")
                seen.add(key)
        eligible[ident] = r.evidence_level is EvidenceLevel.VERIFIED_ORACLE and bool(
            r.hostile_attestations
        )
    return eligible


def _graph(data: Obj, track: str, receipts: dict[str, bool]) -> None:
    sources = _sources(data)
    rejected = {
        a["source_id"] for a in data["anti_slop_audit.json"] if a["slop_verdict"] == "reject"
    }
    failed = {
        a["source_id"]
        for a in data["anti_slop_audit.json"]
        if a["replication_status"] == "failed_replication"
    }
    seen_kinds: set[str] = set()
    claims = _index(data["claim_graph.json"], "claim_id")
    _require(claims, "empty_graph")
    for c in claims.values():
        _fields(
            c,
            "claim_id statement status highest_evidence_tier supporting_source_ids contradicting_source_ids confounders boundary_conditions",
            "witness_receipt_ids acknowledged_source_ids track_class",
        )
        _text(c["statement"])
        _strings(c["confounders"])
        _strings(c["boundary_conditions"])
        kind = c.get("track_class", track)
        _require(kind in ("executable", "empirical") and track in (kind, "hybrid"), "invalid_track")
        seen_kinds.add(kind)
        support = _strings(c["supporting_source_ids"])
        contra = _strings(c["contradicting_source_ids"])
        ack = _strings(c.get("acknowledged_source_ids", []))
        refs = _strings(c.get("witness_receipt_ids", []))
        _require(
            refs <= receipts.keys() and support | contra <= sources.keys(), "dangling_reference"
        )
        _require(not support & contra and ack <= contra, "conflicting_citation")
        _require(not support & rejected, "rejected_support")
        tier = c["highest_evidence_tier"]
        _require(
            tier in TIERS and c["status"] in ("supported", "contested", "refuted", "provisional")
        )
        _require(
            verify_evidence_tier_ceiling(
                claimed_tier=tier,
                source_tiers=[sources[i]["evidence_tier"] for i in (support or contra)],
                ordered_tiers=TIERS,
                default_tier="mechanistic",
            ),
            "tier_inflation",
        )
        claim_err = verify_supported_claim_rules(
            status=c["status"],
            track_kind=kind,
            has_support=bool(support),
            has_failed_support=bool(support & failed),
            unaddressed_contradictions=ack != contra,
            has_receipts=bool(refs),
            all_receipts_eligible=all(receipts[i] for i in refs),
        )
        _require(claim_err is None, claim_err or "unsupported_claim")
    _require(track != "hybrid" or seen_kinds == {"empirical", "executable"}, "invalid_track")
    for h in _index(data["dead_end_ledger.json"], "hypothesis_id").values():
        _fields(h, "hypothesis_id reason_killed", "source_ids receipt_ids")
        _text(h["reason_killed"])
        links = _strings(h.get("source_ids", []))
        proofs = _strings(h.get("receipt_ids", []))
        _require(
            (links or proofs) and links <= sources.keys() and proofs <= receipts.keys(),
            "invalid_dead_end",
        )


def verify_publication(
    bundle: Path,
    publisher_key: bytes,
    *,
    witness_keys: tuple[bytes, ...] = (),
    open_weight_only: bool = False,
) -> Obj:
    """Return the first failure in stable order. Never reflect untrusted text."""
    result: Obj = {"verdict": "REFUSED", "findings": [], "open_weight_only": open_weight_only}
    target = MANIFEST
    try:
        with _directory(bundle) as fd:
            try:
                raw = _read(fd, target)
            except FileNotFoundError:
                raise _Invalid("missing_file") from None
            result["manifest_sha256"] = hashlib.sha256(raw).hexdigest()
            manifest = _decode(raw)
            files = _manifest(manifest, publisher_key, open_weight_only)
            result["publisher_pubkey_hex"] = publisher_key.hex()
            data: Obj = {}
            missing: list[str] = []
            for target in sorted(files):
                spec = files[target]
                try:
                    raw = _read(fd, target)
                except FileNotFoundError:
                    missing.append(target)
                    continue
                _require(
                    file_bound(
                        spec["sha256"],
                        hashlib.sha256(raw).hexdigest(),
                        spec["size_bytes"],
                        len(raw),
                    ),
                    "integrity_mismatch",
                )
                data[target] = _decode(raw, target == "report.md")
            target = "bundle"
            with os.scandir(fd) as entries:
                _require(
                    all(e.name == MANIFEST or e.name in files for e in entries), "unexpected_file"
                )
            if missing:
                target = missing[0]
                raise _Invalid("missing_file")
        target = "report.md"
        _text(data[target])
        target = WITNESS
        receipts = _receipts(data, witness_keys, publisher_key)
        target = "evidence_graph"
        _graph(data, manifest["track_class"], receipts)
        result["verdict"] = "VERIFIED_PUBLICATION"
        return result
    except _Invalid as exc:
        code = str(exc)
        if code == "missing_file":
            result["verdict"] = "INCOMPLETE"
    except (ValueError, TypeError, KeyError, OverflowError, RecursionError, NotADirectoryError):
        code = "invalid_input"
    except OSError as exc:
        if exc.errno in (errno.ENXIO, errno.EISDIR):
            code = "unsafe_file"
        elif exc.errno == errno.ELOOP:
            code = "unsafe_path"
        else:
            raise
    result["findings"] = [
        dict(code=code, severity="error", target_id=target, detail=code.replace("_", " "))
    ]
    return result


def write_certificate(output: Path, result: Obj) -> None:
    """Publish both files in one Linux RENAME_NOREPLACE; no unsafe fallback."""
    if "\x00" in output.name or output.name in ("", ".."):
        raise ValueError("invalid output")
    body = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    markdown = f"# SRPS v0.1: {result['verdict']}\n\n```json\n{body}```\n"
    with _directory(output.parent) as parent:
        stage = ".srps-" + secrets.token_hex(16)
        created: list[str] = []
        fd: int | None = None
        os.mkdir(stage, 0o700, dir_fd=parent)
        try:
            fd = os.open(stage, DIR, dir_fd=parent)
            for name, text in [("certificate.json", body), ("certificate.md", markdown)]:
                file = os.open(
                    name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=fd
                )
                created.append(name)
                with os.fdopen(file, "wb") as stream:
                    stream.write(text.encode())
                    stream.flush()
                    os.fsync(file)
            os.fsync(fd)
            rename = ctypes.CDLL(None, use_errno=True).renameat2
            rename.argtypes = [
                ctypes.c_int,
                ctypes.c_char_p,
                ctypes.c_int,
                ctypes.c_char_p,
                ctypes.c_uint,
            ]
            rename.restype = ctypes.c_int
            if rename(parent, stage.encode(), parent, os.fsencode(output.name), 1):
                error = ctypes.get_errno()
                raise OSError(error, os.strerror(error))
        except BaseException:
            for name in created:
                os.unlink(name, dir_fd=fd)
            os.rmdir(stage, dir_fd=parent)
            raise
        finally:
            if fd is not None:
                os.close(fd)
        os.fsync(parent)
