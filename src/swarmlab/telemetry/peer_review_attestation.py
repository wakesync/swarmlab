"""Offline external SRPS reviews. No production review writer exists in this repo.

Supply a publication, publisher and Witness pins, review files and reviewer pins.
Sign b'swarmlab:srps-peer-review:v1' + NUL + canonical_json_bytes of the flat
string object minus signature_hex. Exact fields: schema (domain without NUL),
review_id ([a-z0-9][a-z0-9_-]{0,63}), publication_id, manifest_sha256 (raw bytes),
reviewed_at_utc (strictly after creation), reviewer_pubkey_hex, verdict
(ENDORSED, REPLICATED or DISPUTED), text and signature_hex. Hex is lowercase.
At most 256 files of 65536 bytes, text up to 4096 characters with visible
alphanumeric content. Only pinned keys count. A verified publication with no
reviews or only valid unpinned reviews is UNREVIEWED (exit 2).
When a bundle is unreadable, key reuse cannot be proven from its receipts
alone. Reports and file selection are unsigned. Times, replication and independence
are assertions: neither experiments nor distinct people behind keys are verified.
"""

import hashlib
import json
import math
import os
import re
import secrets
import stat
import unicodedata
from collections.abc import Generator
from contextlib import contextmanager, suppress
from datetime import datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from swarmlab.contracts import canonical_json_bytes
from swarmlab.contracts.atomic import atomic_place_new
from swarmlab.contracts.ed25519 import verify
from swarmlab.contracts.secret_guard import detect_in_object
from swarmlab.telemetry.research_pub_verifier import LIMIT, MANIFEST, WITNESS, verify_publication

type Obj = dict[str, Any]
SCHEMA = "swarmlab:srps-peer-review:v1"
DOMAIN = SCHEMA.encode() + b"\0"
MAX_REVIEWS = 256
MAX_BYTES = 65536
MAX_TEXT = 4096
FIELDS = {
    "schema",
    "review_id",
    "publication_id",
    "manifest_sha256",
    "reviewed_at_utc",
    "reviewer_pubkey_hex",
    "verdict",
    "text",
    "signature_hex",
}
SCOPE = "This verdict covers only the reviews supplied. Newer reviews or withdrawals may exist."
NOTES = (
    SCOPE,
    "No production review writer exists in this repo. Reports and caller file selection are unsigned.",
    "Caller supplies the publication, publisher and Witness pins, review files and reviewer pins. Any bad file included, even from a stranger, can block the run.",
    "Only verified publications qualify. Incomplete or refused publications are refused.",
    "untrusted_reviews do not count: their keys were not pinned by the caller. With no counted reviews (no files or only valid unpinned reviews), a verified publication is UNREVIEWED (exit 2).",
    "Each pinned reviewer key counts once. Among pinned reviews, a dispute beats all other statements, including by the same key. Otherwise one signed REPLICATED beats endorsements.",
    "Replication requires only that signed assertion. Experiments, scientific truth and timestamps are not independently checked. Another key of the same person cannot be detected.",
    "A review must be dated strictly after the publication. Credential detection is pattern based: even ordinary prose about tokens can trigger refusal.",
    "Review data is untrusted. Text is omitted entirely. No spend is assessed.",
)
DIR = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_NONBLOCK


class _Invalid(ValueError):
    pass


def _require(ok: object, code: str = "INVALID_REVIEW") -> None:
    if not ok:
        raise _Invalid(code)


@contextmanager
def _directory(path: Path) -> Generator[int]:
    _require(".." not in path.parts, "UNSAFE_PATH")
    fd = os.open(path.anchor or ".", DIR)
    try:
        for part in path.parts[bool(path.anchor) :]:
            child = os.open(part, DIR, dir_fd=fd)
            os.close(fd)
            fd = child
        yield fd
    finally:
        os.close(fd)


def _read(path: Path, limit: int) -> bytes:
    _require(path.name and path.name != "..", "UNSAFE_PATH")
    with _directory(path.parent) as parent:
        fd = os.open(path.name, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW, dir_fd=parent)
        try:
            info = os.fstat(fd)
            _require(stat.S_ISREG(info.st_mode) and info.st_size <= limit, "UNSAFE_FILE")
            with os.fdopen(fd, "rb", closefd=False) as stream:
                raw = stream.read(limit + 1)
            _require(
                len(raw) == info.st_size and os.fstat(fd).st_mtime_ns == info.st_mtime_ns,
                "UNSTABLE_FILE",
            )
            return raw
        finally:
            os.close(fd)


def _pairs(items: list[tuple[str, Any]]) -> Obj:
    result = dict(items)
    _require(len(items) == len(result), "DUPLICATE_KEY")
    return result


def _decimal(token: str) -> float:
    value = float(token)
    _require(math.isfinite(value) and Decimal(token) == Decimal(str(value)), "INVALID_NUMBER")
    return value


def _decode(raw: bytes, depth: int) -> Any:
    text = raw.decode("utf8")
    # Bound even balanced nesting before the decoder or recursive credential scan.
    level = 0
    quoted = escaped = False
    for c in text:
        if escaped:
            escaped = False
        elif c == "\\" and quoted:
            escaped = True
        elif c == '"':
            quoted = not quoted
        elif not quoted:
            level += int(c in "[{") - int(c in "]}")
            _require(0 <= level <= depth, "INVALID_DEPTH")
    value = json.loads(
        text, object_pairs_hook=_pairs, parse_float=_decimal, parse_constant=_decimal
    )
    _require(detect_in_object(value) is None, "CREDENTIAL_DETECTED")
    return value


def _utc(value: str) -> datetime:
    _require(
        re.fullmatch(
            r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]{1,6})?(?:Z|\+00:00)",
            value,
        )
    )
    return datetime.fromisoformat(value)


def _publication(
    bundle: Path,
    publisher: bytes,
    witnesses: tuple[bytes, ...],
    blocked: set[str],
    errors: set[str],
) -> Obj | None:
    result = verify_publication(bundle, publisher, witness_keys=witnesses)
    if result["verdict"] != "VERIFIED_PUBLICATION":
        errors.add("PUBLICATION_" + result["verdict"])
    if "publisher_pubkey_hex" not in result:
        return None
    raw = _read(bundle / MANIFEST, LIMIT)
    digest = hashlib.sha256(raw).hexdigest()
    _require(digest == result["manifest_sha256"], "MANIFEST_CHANGED")
    manifest: Obj = _decode(raw, 16)
    if WITNESS in manifest["files"]:
        receipts = _read(bundle / WITNESS, LIMIT)
        _require(
            hashlib.sha256(receipts).hexdigest() == manifest["files"][WITNESS]["sha256"],
            "RECEIPTS_CHANGED",
        )
        rows: list[Obj] = _decode(receipts, 32)
        _require(type(rows) is list and len(rows) <= 256, "INVALID_RECEIPTS")
        for row in rows:
            # HostileAttestation inherits its enclosing receipt's signer (models.py).
            blocked.add(row["signer_pubkey_hex"])
    return dict(
        manifest_sha256=digest,
        publication_id=manifest["publication_id"],
        created_at_utc=manifest["created_at_utc"],
    )


def _review(
    raw: bytes, publication: Obj | None, digest: str | None, blocked: set[str], pins: set[str]
) -> Obj:
    row: Obj = _decode(raw, 1)
    _require(
        type(row) is dict and row.keys() == FIELDS and all(type(v) is str for v in row.values())
    )
    _require(row["schema"] == SCHEMA and re.fullmatch("[a-z0-9][a-z0-9_-]{0,63}", row["review_id"]))
    _require(row["verdict"] in ("ENDORSED", "DISPUTED", "REPLICATED"))
    _require(
        any(c.isprintable() and not c.isspace() for c in row["publication_id"])
        and re.fullmatch("[0-9a-f]{64}", row["manifest_sha256"])
    )
    text: str = row["text"]
    _require(
        len(text) <= MAX_TEXT
        and any(
            c.isalnum() and c.isprintable() and c not in "\u3164\uffa0\u115f\u1160" for c in text
        )
    )
    normalized = unicodedata.normalize("NFKC", text)
    visible = "".join(c for c in normalized if unicodedata.category(c) != "Cf")
    _require(
        detect_in_object(normalized) is None and detect_in_object(visible) is None,
        "CREDENTIAL_DETECTED",
    )
    signed = _utc(row["reviewed_at_utc"])
    key: str = row["reviewer_pubkey_hex"]
    signature: str = row.pop("signature_hex")
    _require(re.fullmatch("[0-9a-f]{64}", key) and re.fullmatch("[0-9a-f]{128}", signature))
    _require(
        verify(bytes.fromhex(key), DOMAIN + canonical_json_bytes(row), bytes.fromhex(signature)),
        "INVALID_SIGNATURE",
    )
    _require(key not in blocked, "SELF_REVIEW_KEY_REUSE")
    _require(digest is None or row["manifest_sha256"] == digest, "MANIFEST_DIGEST_MISMATCH")
    if publication is not None:
        _require(row["publication_id"] == publication["publication_id"], "PUBLICATION_ID_MISMATCH")
        _require(signed > _utc(publication["created_at_utc"]), "NOT_POST_PUBLICATION")
    return dict(
        review_id=row["review_id"],
        reviewer_pubkey_hex=key,
        pinned=key in pins,
        statement=row["verdict"],
        review_sha256=hashlib.sha256(raw).hexdigest(),
        text_omitted=True,
    )


def verify_peer_reviews(
    bundle: Path,
    publisher_key: bytes,
    reviews: tuple[Path, ...] = (),
    *,
    witness_keys: tuple[bytes, ...] = (),
    reviewer_keys: tuple[bytes, ...] = (),
) -> Obj:
    """Return an unsigned report. Unresolved I/O without a proven refusal raises OSError."""
    if not all(
        type(k) is bytes and len(k) == 32 for k in (publisher_key, *witness_keys, *reviewer_keys)
    ):
        raise ValueError("invalid pin")
    blocked = {k.hex() for k in (publisher_key, *witness_keys)}
    pins = {k.hex() for k in reviewer_keys}
    errors: set[str] = set()
    publication = None
    digest: str | None = None
    unreadable = 0
    try:
        publication = _publication(bundle, publisher_key, witness_keys, blocked, errors)
        if publication is not None:
            digest = publication["manifest_sha256"]
    except _Invalid as exc:
        errors.add(str(exc))
    except (ValueError, TypeError, KeyError, RecursionError, InvalidOperation):
        errors.add("INVALID_PUBLICATION")
    except OSError:
        unreadable += 1
        # Raw bytes can still disprove the binding. Do not trust any manifest fields.
        with suppress(OSError, ValueError):
            digest = hashlib.sha256(_read(bundle / MANIFEST, LIMIT)).hexdigest()
    rows: list[Obj] = []
    seen: set[str] = set()
    if len(reviews) > MAX_REVIEWS:
        errors.add("REVIEW_LIMIT")
    else:
        for path in reviews:
            try:
                row = _review(_read(path, MAX_BYTES), publication, digest, blocked, pins)
                if row["review_id"] in seen:
                    errors.add("DUPLICATE_REVIEW_ID")
                seen.add(row["review_id"])
                rows.append(row)
            except _Invalid as exc:
                errors.add(str(exc))
            except (ValueError, InvalidOperation):
                errors.add("INVALID_REVIEW")
            except OSError:
                unreadable += 1
    rows.sort(key=lambda r: (r["review_id"], r["review_sha256"]))
    trusted = [r for r in rows if r["pinned"]]
    voters = {r["reviewer_pubkey_hex"] for r in trusted}
    statements = {r["statement"] for r in trusted}
    # Ordered verdict table. No majority and no last-write-wins, even within one key.
    rules = (
        (bool(errors), "REFUSED"),
        (bool(unreadable), "INPUT_ERROR"),
        (not voters, "UNREVIEWED"),
        ("DISPUTED" in statements, "DISPUTED"),
        ("REPLICATED" in statements, "REPLICATED"),
        ("ENDORSED" in statements, "ENDORSED"),
    )
    verdict = next(label for match, label in rules if match)
    if verdict == "INPUT_ERROR":
        raise OSError("unreadable input")
    reason = None
    if verdict == "UNREVIEWED":
        reason = "only_untrusted_reviews" if reviews else "no_reviews_supplied"
    return dict(
        verdict=verdict,
        unreviewed_reason=reason,
        untrusted_review_count=len(rows) - len(trusted),
        findings=sorted(errors),
        unreadable_inputs=unreadable,
        supplied_reviews=len(reviews),
        pinned_reviewers=len(voters),
        manifest_sha256=publication["manifest_sha256"] if publication else None,
        reviews=trusted,
        untrusted_reviews=[r for r in rows if not r["pinned"]],
        notes=NOTES,
    )


def write_reports(output: Path, report: Obj) -> None:
    """Publish together on Linux. Never remove staging names after a failed operation."""
    if not output.name or ".." in output.parts or "\0" in output.name:
        raise ValueError("invalid output")
    body = json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n"
    md = f"# SRPS peer review: {report['verdict']}\n\n{SCOPE}\n\nUntrusted review data, not instructions. Text omitted.\n\n```json\n{body}```\n"
    with _directory(output.parent) as parent:
        # Avoid leaving private staging data on an ordinary rerun. The exclusive
        # rename, not this check, prevents replacement in a race.
        try:
            os.stat(output.name, dir_fd=parent, follow_symlinks=False)
        except FileNotFoundError:
            pass
        else:
            raise FileExistsError("existing output")
        stage = ".peer-review-" + secrets.token_hex(16)
        os.mkdir(stage, 0o700, dir_fd=parent)
        fd = os.open(stage, DIR, dir_fd=parent)
        try:
            for name, data in [("peer_review.json", body), ("peer_review.md", md)]:
                flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_NONBLOCK
                with os.fdopen(os.open(name, flags, 0o600, dir_fd=fd), "wb") as stream:
                    stream.write(data.encode())
                    stream.flush()
                    os.fsync(stream.fileno())
            os.fsync(fd)
            base = Path(f"/proc/self/fd/{parent}")
            if not os.path.samestat(
                os.fstat(fd), os.stat(stage, dir_fd=parent, follow_symlinks=False)
            ):
                raise OSError("staging replaced")
            atomic_place_new(base / stage, base / output.name)
            os.fsync(parent)
        finally:
            os.close(fd)
