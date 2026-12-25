"""Offline killed-hypothesis audit. New v1 formats; no in-repo writer.

UTF-8, at most 1 MiB per input. Ledger: JSON array or JSONL (one object
per line), 1..256 entries with exactly ENTRY fields. Proposals: JSON array
of 0..1024 objects with COMMON fields. Both allow one extra signed (ledger)
or unsigned (proposal) boundary_condition_delta. IDs match an ASCII letter
or digit followed by up to 127 letters, digits, dots, underscores, colons,
slashes, plus signs or hyphens. Each reference list holds at most 64 distinct IDs; the publisher
must supply the matching source records and signed receipts separately.

B = canonical_json_bytes of the decoded entry excluding exactly entry_sha256
and signature_hex (sorted compact UTF-8 JSON, no trailing LF). entry_sha256
is lowercase SHA-256 hex of B. signature_hex is lowercase Ed25519 signature
hex over b"swarmlab.killed_hypothesis.v1\\n" + B. Thus both cover seq,
prev_entry_sha256, optional boundary_condition_delta and every other body
field, as supplied, before any screening normalization. Order comes from
seq, not from the recorded times, which may run backwards.

Topic and mechanism (1..128 code points) and delta (1..256) accept printable
Unicode: no category C or Z except ASCII space, and no INVISIBLE filler, joiner
or variation selector (even inside visible text). Only a delta may also contain
the IGNORED characters: the joiners U+200C and U+200D, which ordinary Persian,
Hindi and Sinhala need, and U+1D159, a symbol that shows nothing. They count
toward the length and are hashed and signed as supplied, but are removed before
a delta is folded, compared or checked for content; credentials are sought both
with and without them. No output shows a delta. Fold by NFKC, casefold, then
NFKC. Then map U+2010 through U+2015 and U+2212 to ASCII hyphen-minus,
U+2018 and U+2019 to ASCII apostrophe, U+201C and U+201D to ASCII double
quote. In topic and mechanism collapse each run of ASCII spaces, dots, hyphens
or underscores to one hyphen and strip edge hyphens. Require an alphanumeric
and a result of at most 128 code points. Signed mechanism keys must already
be canonical. Look-alike letters from different alphabets can stay distinct.
Delta comparison uses the same folding but retains operators and decimals;
see _condition for its punctuation rules. It must contain an alphanumeric after
the first NFKC: casefold would turn the lone combining mark U+0345 into a letter.

Supply a dedicated pinned ledger public key. Without its secret an editor can
change JSON presentation, withhold data, alter unsigned proposals or replace
unsigned reports, but cannot change signed content or splice unrelated links.
A genuine prefix or old signed branch passes unless the caller independently
pins a current head (count alone cannot distinguish equal-length forks).
No check of evidence, truth, signer honesty, or proposal completeness.
Rewording with a different key can evade matching; deltas are declarations.
"""

import errno
import hashlib
import os
import re
import secrets
import stat
import unicodedata
from collections.abc import Generator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

from swarmlab.contracts.atomic import atomic_place_new
from swarmlab.contracts.ed25519 import verify
from swarmlab.contracts.harness_policy import loads_strict_json
from swarmlab.contracts.hashing import canonical_json_bytes, canonical_sha256
from swarmlab.contracts.secret_guard import detect_credential, detect_in_object

type Row = dict[str, Any]
DOMAIN = b"swarmlab.killed_hypothesis.v1\n"
ZERO = "0" * 64
MAX_BYTES = 1024 * 1024
MAX_ENTRIES = 256
MAX_PROPOSALS = 1024
DIR = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_NONBLOCK
COMMON = {"hypothesis_id", "topic", "mechanism_key", "claim_sha256"}
ENTRY = COMMON | {
    "seq",
    "track_class",
    "reason_killed",
    "evidence_receipt_ids",
    "source_ids",
    "recorded_at_utc",
    "prev_entry_sha256",
    "entry_sha256",
    "signature_hex",
}
DELTA = "boundary_condition_delta"
REASONS = (
    "ab_null_result",
    "ab_regression",
    "failed_replication",
    "causality_violation",
    "antislop_rejected",
    "infeasible_cost",
)
LIMITS = (
    "Offline only. Supply a dedicated pinned ledger public key and independently current head; "
    "otherwise later entries may be missing. An optional count alone cannot detect an equal-length fork. "
    "Proposals and outputs are unsigned. Deltas are declared, not verified. A changed claim digest "
    "and different topic or mechanism can evade matching. Look-alike letters from different alphabets "
    "can stay distinct. Evidence and scientific truth are not checked. "
    "Supply referenced sources and receipts in the signed SRPS publication. "
    "Without a verified nonempty ledger, dead_end_ledger.json is null, not a usable SRPS component."
)


class Invalid(ValueError):
    """Only static finding codes may cross the reporting boundary."""


def _require(ok: object, code: str = "invalid_record") -> None:
    if not ok:
        raise Invalid(code)


def _matches(value: Any, pattern: str) -> bool:
    return type(value) is str and re.fullmatch(pattern, value, re.ASCII) is not None


def fingerprint(value: str) -> str:
    """Canonical topic or mechanism, as defined by the module's v1 format."""
    _require(_printable(value, 128), "invalid_fingerprint")
    key = re.sub(r"[ ._-]+", "-", _fold(value)).strip("-")
    _require(len(key) <= 128 and any(c.isalnum() for c in key), "invalid_fingerprint")
    return key


# Typographic dashes, minus and quotes that NFKC leaves distinct from ASCII.
TYPOGRAPHIC = str.maketrans(
    dict.fromkeys("\u2010\u2011\u2012\u2013\u2014\u2015\u2212", "-")
    | dict.fromkeys("\u2018\u2019", "'")
    | dict.fromkeys("\u201c\u201d", '"')
)


# Blank or default-ignorable characters outside categories C and Z. Some are
# letters to str.isalnum, so they could pass as a visible label or condition.
# A delta may contain U+1D159, because _delta removes IGNORED before this check.
INVISIBLE = re.compile(
    "[\u034f\u115f\u1160\u17b4\u17b5\u180b-\u180f\u2800\u3164\ufe00-\ufe0f\uffa0"
    "\U00013441\U00013442\U00016fe4\U0001d159\U000e0100-\U000e01ef]"
)

# Accepted in a delta but never a difference: ZWNJ, ZWJ and the null notehead.
IGNORED: dict[int, None] = dict.fromkeys((0x200C, 0x200D, 0x1D159))


def _fold(value: str) -> str:
    text = unicodedata.normalize("NFKC", unicodedata.normalize("NFKC", value).casefold())
    return text.translate(TYPOGRAPHIC)


def _printable(value: Any, limit: int) -> bool:
    # No control, format, surrogate, private-use, unassigned or invisible characters, no line breaks.
    return (
        type(value) is str
        and 0 < len(value) <= limit
        and all(c == " " or unicodedata.category(c)[0] not in "CZ" for c in value)
        and INVISIBLE.search(value) is None
    )


def _plain(value: str) -> str:
    """Letters, marks and digits only, one space between words, at most 80 characters."""
    kept = "".join(c if unicodedata.category(c)[0] in "LM" or c.isdigit() else " " for c in value)
    text = " ".join(kept.split())
    return text if len(text) <= 80 else text[:80].rstrip() + " (cut)"


def _identifier(value: Any) -> str:
    _require(_matches(value, r"[A-Za-z0-9][A-Za-z0-9._:/+-]{0,127}"), "invalid_id")
    return value


def _condition(value: str) -> str:
    """Ignore spacing, trailing punctuation (except percent/per mille), and
    word-separating underscores or hyphens. Preserve signs before numbers,
    internal decimal points and mathematical symbols such as <, >, + and =.
    Ignore surrounding quotes, backticks and asterisks and opening brackets
    or bullets before words. Ignore IGNORED characters anywhere. Some real
    changes still compare equal: [0,1) and [0,1], 10 mW and 10 MW, n=10² and
    n=102, and words or emoji that differ only by a joiner, such as Persian
    "alone" and "bodies" (with U+200C). Reword such conditions to make the
    distinction explicit.
    """
    # Remove first, so that they cannot affect composition, words, signs or edges.
    text = "".join(_fold(value.translate(IGNORED)).split())
    # Leading quotes and Markdown marks, or a bracket or bullet before a word.
    wrappers = "\"'`*"
    text = text.lstrip(wrappers)
    word = text.lstrip(wrappers + "([{-")
    if word[:1].isalpha():
        text = word
    end = len(text)
    while end and (
        text[end - 1] == "`"
        or (unicodedata.category(text[end - 1]).startswith("P") and text[end - 1] not in "%‰‱")
    ):
        end -= 1
    # A hyphen before a digit may denote a negative threshold rather than a word break.
    return re.sub(r"(?<=\w)[_-]+(?=[^\W\d_])|(?<=\w)_+(?=\d)", "", text[:end])


def _delta(row: Row) -> str | None:
    if DELTA not in row:
        return None
    value = row[DELTA]
    # The limit counts the original text; every other rule sees it without IGNORED.
    _require(type(value) is str and len(value) <= 256, "invalid_delta")
    text = value.translate(IGNORED)
    _require(_printable(text, 256), "invalid_delta")
    # Before casefold, which turns the combining mark U+0345 into a letter.
    _require(any(c.isalnum() for c in unicodedata.normalize("NFKC", text)), "invalid_delta")
    return _condition(value)


def _validate(rows: list[Row], ledger: bool) -> None:
    required = ENTRY if ledger else COMMON
    seen: set[str] = set()
    for row in rows:
        _require(
            type(row) is dict and required <= row.keys() <= required | {DELTA}, "invalid_fields"
        )
        ident = _identifier(row["hypothesis_id"])
        _require(ident not in seen, "duplicate_hypothesis")
        seen.add(ident)
        _require(_matches(row["claim_sha256"], r"[a-f0-9]{64}"), "invalid_claim")
        fingerprint(row["topic"])
        key = fingerprint(row["mechanism_key"])
        _delta(row)
        if ledger:
            _require(type(row["seq"]) is int, "invalid_sequence")
            _require(key == row["mechanism_key"], "noncanonical_key")
            _require(row["track_class"] in ("executable", "empirical", "hybrid"))
            _require(row["reason_killed"] in REASONS)
            timestamp = row["recorded_at_utc"]
            _require(
                _matches(timestamp, r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d{1,6})?(?:Z|\+00:00)")
            )
            datetime.fromisoformat(timestamp)
            for name in ("source_ids", "evidence_receipt_ids"):
                refs = row[name]
                _require(
                    type(refs) is list
                    and len(refs) <= 64
                    and len({_identifier(x) for x in refs}) == len(refs),
                    "invalid_references",
                )
            _require(row["source_ids"] or row["evidence_receipt_ids"], "missing_evidence")
            _require(_matches(row["signature_hex"], r"[a-f0-9]{128}"), "invalid_signature")
            for field in ("prev_entry_sha256", "entry_sha256"):
                _require(_matches(row[field], r"[a-f0-9]{64}"), "invalid_hash")
        _require(detect_in_object(row) is None, "credential_detected")
        # An ignored character must not hide a credential by splitting it.
        _require(
            detect_credential(row.get(DELTA, "").translate(IGNORED)) is None, "credential_detected"
        )


def _chain(rows: list[Row], public_key: bytes, head: str | None, count: int | None) -> None:
    previous = ZERO
    for seq, row in enumerate(rows, 1):
        _require(row["seq"] == seq, "invalid_sequence")
        _require(row["prev_entry_sha256"] == previous, "broken_link")
        body = canonical_json_bytes(
            {k: v for k, v in row.items() if k not in ("signature_hex", "entry_sha256")}
        )
        previous = hashlib.sha256(body).hexdigest()
        _require(row["entry_sha256"] == previous, "hash_mismatch")
        _require(
            verify(public_key, DOMAIN + body, bytes.fromhex(row["signature_hex"])),
            "invalid_signature",
        )
    _require(count is None or (type(count) is int and count == len(rows)), "count_mismatch")
    _require(head is None or head == previous, "head_mismatch")


def _pair(row: Row) -> tuple[str, str]:
    return fingerprint(row["topic"]), fingerprint(row["mechanism_key"])


def _prior_values(row: Row) -> set[str | None]:
    # Repeating an existing label is not a new condition either.
    values = {_delta(row)}
    for name in (*COMMON, "reason_killed", "track_class"):
        values.add(_condition(row[name]))
    return values


def _screen(rows: list[Row], proposals: list[Row]) -> list[Row]:
    # Keep a bounded witness per proposal, even when every row matches.
    indexed = [(row, _pair(row), _prior_values(row)) for row in rows]
    matches: list[Row] = []
    for index, candidate in enumerate(proposals, 1):
        pair, delta = _pair(candidate), _delta(candidate)
        hit = None
        for row, prior_pair, prior_values in indexed:
            claim = row["claim_sha256"] == candidate["claim_sha256"]
            if not claim and pair != prior_pair:
                continue
            blocked = delta is None or delta in prior_values
            if hit is None or blocked:
                hit = dict(
                    proposal_index=index,
                    seq=row["seq"],
                    by_claim=claim,
                    by_pair=pair == prior_pair,
                    blocked=blocked,
                )
            if blocked:
                break
        if hit is not None:
            matches.append(hit)
    return matches


@contextmanager
def _parent(path: Path) -> Generator[int]:
    _require(path.name and ".." not in path.parts and "\x00" not in str(path), "unsafe_path")
    fd = os.open(path.anchor or ".", DIR)
    try:
        for part in path.parts[bool(path.anchor) : -1]:
            child = os.open(part, DIR, dir_fd=fd)
            os.close(fd)
            fd = child
        yield fd
    finally:
        os.close(fd)


def _read(path: Path) -> bytes:
    with _parent(path) as parent:
        fd = os.open(
            path.name, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW | os.O_NOCTTY, dir_fd=parent
        )
        try:
            info = os.fstat(fd)
            _require(stat.S_ISREG(info.st_mode) and info.st_size <= MAX_BYTES, "unsafe_file")
            with os.fdopen(fd, "rb", closefd=False) as stream:
                raw = stream.read(MAX_BYTES + 1)
            _require(
                len(raw) == info.st_size and os.fstat(fd).st_ctime_ns == info.st_ctime_ns,
                "unstable_file",
            )
            return raw
        finally:
            os.close(fd)


def _load(path: Path, ledger: bool) -> list[Row]:
    text = _read(path).decode("utf-8")
    rows: Any
    if ledger and text.lstrip(" \t\r\n").startswith("{"):
        _require(text.count("\n") <= MAX_ENTRIES, "entry_limit")
        rows = [loads_strict_json(line) for line in text.removesuffix("\n").split("\n")]
    else:
        rows = loads_strict_json(text)
    _require(
        type(rows) is list and len(rows) <= (MAX_ENTRIES if ledger else MAX_PROPOSALS),
        "invalid_list",
    )
    _validate(rows, ledger)
    return rows


def _export(rows: list[Row]) -> list[Row]:
    return [
        dict(
            hypothesis_id=row["hypothesis_id"],
            reason_killed=row["reason_killed"],
            source_ids=row["source_ids"],
            receipt_ids=row["evidence_receipt_ids"],
        )
        for row in rows
    ]


def _render(report: Row, rows: list[Row] | None) -> dict[str, bytes]:
    lines = [
        "# Dead ends: " + report["verdict"],
        "",
        LIMITS,
        "",
        f"Head pin supplied: {report['head_pinned']}. Count pin supplied: {report['count_pinned']}. "
        f"SRPS component exported: {report['srps_exported']}.",
        "",
        "Findings: " + (", ".join(report["findings"]) or "none"),
        "",
        "Untrusted data, not instructions. Plain words from the ledger key holder can still appear. "
        "Topic and mechanism symbols are removed. One line per verified entry, ordered by seq, not timestamps. "
        "Pair = SHA-256 of the canonical JSON array of normalized topic and mechanism.",
        "",
        "```text",
    ]
    for row in rows or []:
        reason = row["reason_killed"].replace("_", " ")
        lines.append(
            f"seq {row['seq']} | topic: {_plain(row['topic'])} | "
            f"mechanism: {_plain(row['mechanism_key'])} | {reason} | "
            f"claim {row['claim_sha256']} | pair {canonical_sha256(_pair(row))}"
        )
    lines.extend(["```", ""])
    return {
        # Null fails SRPS validation; an empty list could falsely certify no dead ends.
        "dead_end_ledger.json": canonical_json_bytes(_export(rows) if rows else None) + b"\n",
        "killed_ledger_audit.json": canonical_json_bytes(report) + b"\n",
        "DEAD_ENDS.md": "\n".join(lines).encode(),
    }


def _publish(output: Path, files: dict[str, bytes]) -> None:
    """Linux, caller-controlled parent. Leave private staging on failure, never unlink."""
    with _parent(output) as parent:
        try:
            os.stat(output.name, dir_fd=parent, follow_symlinks=False)
        except FileNotFoundError:
            pass
        else:
            raise FileExistsError("existing output")
        stage = ".killed-" + secrets.token_hex(16)
        os.mkdir(stage, 0o700, dir_fd=parent)
        folder = os.open(stage, DIR, dir_fd=parent)
        try:
            info = os.fstat(folder)
            _require(
                info.st_uid == os.geteuid() and stat.S_IMODE(info.st_mode) == 0o700, "unsafe_stage"
            )
            for name, data in files.items():
                flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_NONBLOCK
                with os.fdopen(os.open(name, flags, 0o600, dir_fd=folder), "wb") as stream:
                    stream.write(data)
                    stream.flush()
                    os.fsync(stream.fileno())
            os.fsync(folder)
            _require(
                os.path.samestat(info, os.stat(stage, dir_fd=parent, follow_symlinks=False)),
                "stage_changed",
            )
            base = Path(f"/proc/self/fd/{parent}")
            atomic_place_new(base / stage, base / output.name)
            os.fsync(parent)
        finally:
            os.close(folder)


def run(
    ledger: Path,
    public_key: bytes,
    output: Path,
    *,
    proposals: Path | None = None,
    head: str | None = None,
    count: int | None = None,
) -> str:
    """Check a UTF-8 JSON array or JSONL ledger and optional JSON proposal array.

    Proposals require exactly hypothesis_id, topic, mechanism_key, claim_sha256;
    either format may also declare boundary_condition_delta (printable Unicode
    containing an alphanumeric; U+200C, U+200D and U+1D159 are accepted but
    ignored). After _condition normalization it must differ
    from every matched signed delta and identifying label to unblock.
    Missing files or an empty ledger are incomplete unless a refusal is known.
    A missing, empty or refused ledger produces JSON null instead of an SRPS array.
    """
    findings: list[str] = []
    refused = False
    entries = None
    candidates = None
    for role, path in [("ledger", ledger), ("proposals", proposals)]:
        if path is None:
            continue
        try:
            rows = _load(path, role == "ledger")
            if role == "ledger":
                _chain(rows, public_key, head, count)
                if not rows:
                    findings.append("ledger_empty")
                else:
                    entries = rows
            else:
                candidates = rows
            continue
        except FileNotFoundError:
            findings.append(role + "_missing")
            continue
        except Invalid as exc:
            code = str(exc)
        except OSError as exc:
            if exc.errno not in (errno.ELOOP, errno.ENOTDIR, errno.ENXIO, errno.EISDIR):
                raise
            code = "unsafe_file"
        except (ValueError, TypeError, OverflowError, RecursionError):
            code = "invalid_input"
        findings.append(role + "_" + code)
        refused = True
    matches = _screen(entries, candidates) if entries and candidates is not None else []
    if any(hit["blocked"] for hit in matches):
        findings.append("zombie_blocked")
        refused = True
    if refused:
        verdict = "REFUSED"
    elif findings:
        verdict = "INCOMPLETE"
    else:
        verdict = "CLEAR" if proposals is not None else "VALID"
    report: Row = dict(
        verdict=verdict,
        limits=LIMITS,
        findings=findings,
        matches=matches,
        head_pinned=head is not None,
        count_pinned=count is not None,
        verified_count=len(entries) if entries else None,
        verified_head=entries[-1]["entry_sha256"] if entries else None,
        proposals_requested=proposals is not None,
        proposal_count=len(candidates) if candidates is not None else None,
        srps_exported=bool(entries),
    )
    _publish(output, _render(report, entries))
    return verdict
