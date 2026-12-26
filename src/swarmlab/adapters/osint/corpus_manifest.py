"""Offline SRPS v0.1 corpus export. ProxyReceiptLog has no disk writer.

New directory convention: fetch_log.jsonl is one complete ProxyReceipt per
line in append order. blobs/<body_sha256> holds each full FetchResult.body
(including failures). metadata.json is an unsigned caller declaration:
{max_stored_text_chars, sources: [{receipt_id, source_id, source_kind,
evidence_tier, study_group_id, optional doi and title}]}, one per 2xx receipt.
Shared normalized DOIs join declared groups transitively; equal titles only hint.
For 2xx responses, the first line at a final URL is primary. A refetch with
identical bytes is a repeat; changed bytes (including HEAD before a nonempty
GET) conflict. Different final URLs with identical bytes, even two empty
responses or a DOI and its landing page, need a shared study declaration on
the primary captures even if their DOI matches. Repeat DOIs and titles count
for the first capture's group. Example tokens on ordinary pages can trigger
refusal. Identical bodies export once under the smallest primary source ID. Sequence
numbers are one-based log lines, not fields in the receipts. No HTTP method
is recorded. URL screening is best effort:
?code= is not caught. Body scanning checks tokens only, so an assignment such
as password=... inside a page is not refused. Bodies are never exported.
The final URL is the exact locator; no URL equivalence is inferred. Supply
regular files without group/other write bits in a stable snapshot. Limits:
4096 receipts, 4 MiB per JSON/JSONL input, 8 MiB per body and 64 MiB across
receipts. NULs in text/* are refused; binary bodies may contain NULs.
Only 2xx responses are sources; a partial upstream response can still be 2xx.

The proxy rejects oversized responses before recording. It clips decoded text,
not body bytes. Replay the declared log character limit against full bodies and
check both text hashes. retained_bytes counts the UTF-8 encoding of retained
decoded characters, not wire bytes. Only clipping can confirm the declared cap.
This cannot detect upstream omissions, false metadata, or rewritten history
without a trusted external head. Outputs are unsigned;
only corpus_manifest.json belongs in a separately signed publication.
"""

import hashlib
import os
import re
import secrets
import stat
from collections.abc import Generator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Annotated, Any, Literal
from urllib.parse import unquote, urlsplit

from pydantic import BaseModel, ConfigDict, Field

from swarmlab.adapters.osint.egress_proxy import (
    GENESIS_CHAIN_SHA256,
    ProxyReceipt,
    ProxyReceiptLog,
    compute_chain_sha256,
    compute_proxy_receipt_id,
)
from swarmlab.adapters.osint.viewport import has_url_secrets
from swarmlab.contracts.atomic import atomic_place_new
from swarmlab.contracts.harness_policy import loads_strict_json
from swarmlab.contracts.hashing import canonical_json_bytes
from swarmlab.contracts.secret_guard import detect_credential, detect_in_object

type Obj = dict[str, Any]
LIMIT = 4 * 1024 * 1024
MAX_ROWS = 4096
MAX_BODY = 8 * 1024 * 1024
MAX_TOTAL = 64 * 1024 * 1024
DIR = os.O_DIRECTORY | os.O_RDONLY | os.O_NOFOLLOW
NOTICE = (
    "Unsigned log, metadata and export. Supply full bodies, the log text limit, "
    "source and study declarations and an independently trusted head. Without it a "
    "rewrite or cut tail can go undetected. Upstream omissions, false declarations "
    "and scientific validity cannot be checked. Receipts omit the HTTP method; "
    "a 2xx response can be partial. The first 2xx at a final URL is primary. "
    "Identical refetches are repeats; changed bytes conflict, including HEAD before "
    "a nonempty GET. Identical bodies at different final URLs (even two empty "
    "responses or a DOI and its landing page) require a shared study declaration "
    "and export once. Different first-capture group IDs for identical content are "
    "refused even with a shared DOI. Repeat DOIs and titles count for the first "
    "capture's group. Sequences are one-based log lines. URL screening is best "
    "effort: ?code= is not caught. Bodies are never exported and are scanned for "
    "tokens only. Example tokens in ordinary pages can refuse the corpus; "
    "password assignments inside a page are not refused. Truncation "
    "means decoded characters were clipped; retained_bytes counts UTF-8 bytes of "
    "the retained text, not wire bytes. Only clipping confirms the declared limit. "
    "Shared normalized DOIs join study IDs transitively under the smallest ID; "
    "equal titles only suggest review. The smallest source ID is primary, not "
    "necessarily strongest."
)

_Id = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$")]


class _Source(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    receipt_id: str = Field(pattern=r"^[a-f0-9]{64}$")
    source_id: _Id
    study_group_id: _Id
    doi: str | None = Field(default=None, max_length=512)
    title: str | None = Field(default=None, max_length=1024)
    source_kind: Literal["paper", "preprint", "journal", "blog", "post", "dataset", "code_repo"]
    evidence_tier: Literal[
        "primary_code",
        "computational_benchmark",
        "mechanistic",
        "animal",
        "observational",
        "rct",
        "meta_analysis",
    ]


class _Metadata(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    max_stored_text_chars: int = Field(ge=64, le=10_000_000)
    sources: list[_Source] = Field(max_length=MAX_ROWS)


class _Invalid(ValueError):
    pass


def _require(ok: object, code: str) -> None:
    if not ok:
        raise _Invalid(code)


@contextmanager
def _directory(path: Path) -> Generator[int]:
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


def _read(fd: int, name: str, limit: int = LIMIT) -> bytes:
    file = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_NOCTTY, dir_fd=fd)
    try:
        info = os.fstat(file)
        _require(
            stat.S_ISREG(info.st_mode) and not info.st_mode & 0o022 and info.st_size <= limit,
            "unsafe_file",
        )
        with os.fdopen(file, "rb", closefd=False) as stream:
            raw = stream.read(limit + 1)
        _require(len(raw) == info.st_size, "unstable_file")
        return raw
    finally:
        os.close(file)


def _optional(fd: int, name: str) -> bytes | None:
    try:
        return _read(fd, name)
    except FileNotFoundError:
        return None


def _json(raw: bytes) -> object:
    data = loads_strict_json(raw.decode())
    _require(detect_in_object(data) is None, "credential_detected")
    return data


def _utc(ms: int) -> str:
    at = datetime(1970, 1, 1, tzinfo=UTC) + timedelta(milliseconds=ms)
    return at.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _check_locator(url: str) -> None:
    parsed = urlsplit(url)
    decoded = unquote(url)
    _require(
        url.isprintable()
        and not any(c.isspace() for c in url)
        and parsed.scheme in ("http", "https")
        and parsed.hostname
        and not has_url_secrets(url)
        and not re.search(r"(?:signature|token|ticket|session_?id|sharedkey)=[^&;]", decoded, re.I)
        and not re.search(r"[^/?&:=@]+:[^/?&@]+@", unquote(parsed.query)),
        "invalid_locator",
    )


def _check_captures(rows: dict[str, ProxyReceipt], sources: list[_Source]) -> None:
    """No metadata declaration can reconcile conflicting bytes at a locator."""
    locators: dict[str, tuple[str, int]] = {}
    declarations = {s.receipt_id: s.study_group_id for s in sources}
    digests: dict[str, tuple[str, int]] = {}
    for line, r in enumerate(rows.values(), 1):
        if 200 <= r.status_code < 300:
            digest, first = locators.setdefault(r.final_url, (r.body_sha256, line))
            if digest != r.body_sha256:
                raise _Invalid(f"conflicting_capture: lines {first} and {line}")
            # Only the primary declaration qualifies, never a repeat or a title hint.
            if first == line and r.receipt_id in declarations:
                group = declarations[r.receipt_id]
                declared, other = digests.setdefault(digest, (group, line))
                if declared != group:
                    raise _Invalid(f"unlinked_content: lines {other} and {line}")


def _chain(raw: bytes, pin: str | None) -> dict[str, ProxyReceipt]:
    rows: dict[str, ProxyReceipt] = {}
    prev = GENESIS_CHAIN_SHA256
    run = None
    _require(raw.count(b"\n") <= MAX_ROWS, "row_limit")
    for line in raw.removesuffix(b"\n").split(b"\n") if raw else ():
        _require(len(rows) < MAX_ROWS, "row_limit")
        r = ProxyReceipt.model_validate(_json(line), strict=True)
        _require(r.model_fields_set == ProxyReceipt.model_fields.keys(), "missing_field")
        run = run or r.run_id
        _require(run.strip() and run == r.run_id and r.prev_chain_sha256 == prev, "broken_link")
        payload = r.model_dump(exclude={"chain_sha256"})
        _require(compute_chain_sha256(prev, payload) == r.chain_sha256, "chain_digest")
        del payload["receipt_id"]
        _require(
            compute_proxy_receipt_id(**payload) == r.receipt_id and r.receipt_id not in rows,
            "receipt_id",
        )
        _require(r.byte_length <= MAX_BODY, "body_limit")
        _check_locator(r.url)
        _check_locator(r.final_url)
        _utc(r.ts_ms)
        rows[r.receipt_id] = r
        prev = r.chain_sha256
    _require(pin is None or prev == pin, "head_mismatch")
    return rows


def _replay(r: ProxyReceipt, raw: bytes, limit: int) -> tuple[str, ProxyReceipt]:
    """Use the proxy's own charset selection, replacement and normalization."""
    log = ProxyReceiptLog(r.run_id, max_stored_text_chars=limit)
    fields = r.model_dump(
        include={
            "agent_id",
            "url",
            "final_url",
            "resolved_ip",
            "status_code",
            "ts_ms",
            "content_type",
        }
    )
    try:
        replay = log.record(body=raw, **fields)
    except (LookupError, ValueError, TypeError, OverflowError, AssertionError) as exc:
        raise _Invalid("invalid_encoding") from exc
    text = log.get_text(replay.receipt_id)
    if text is None:
        raise _Invalid("missing_replay")
    return text, replay


def _screen_body(text: str) -> None:
    """Apply one credential screen to receipted and missing-log bodies."""
    _require(detect_credential(text, tokens_only=True) is None, "unsafe_body")
    _require(
        not re.search(r"(?im)^[ \t]*(?:x-)?api-key:[ \t]*[a-z0-9._~+/=-]{8,}[ \t]*\r?$", text),
        "unsafe_body",
    )


def _verify_body(r: ProxyReceipt, raw: bytes, cap: int | None) -> tuple[int, bool]:
    _require(r.byte_length == len(raw), "body_length")
    text, replay = _replay(r, raw, 10_000_001)
    _require(len(text) <= 10_000_000, "decoded_limit")
    # Binary bodies may include NULs. Do not treat them as embedded text terminators.
    if r.content_type.strip().lower().startswith("text/"):
        _require("\x00" not in text, "nul_in_text")
    _screen_body(text)
    clipped = text
    if cap is not None and len(text) > cap:
        clipped, replay = _replay(r, raw, cap)
    if cap is not None or len(text) <= 64 or r.raw_text_sha256 == replay.raw_text_sha256:
        _require(
            r.raw_text_sha256 == replay.raw_text_sha256
            and r.normalized_text_sha256 == replay.normalized_text_sha256,
            "text_digest",
        )
    return len(clipped.encode()), len(clipped) < len(text)


def _bodies(
    root: int, rows: dict[str, ProxyReceipt], have_log: bool, cap: int | None
) -> dict[str, tuple[int, bool]]:
    expected: dict[str, list[ProxyReceipt]] = {}
    for receipt in rows.values():
        expected.setdefault(receipt.body_sha256, []).append(receipt)
    _require(sum(r.byte_length for r in rows.values()) <= MAX_TOTAL, "total_limit")
    retained: dict[str, tuple[int, bool]] = {}
    try:
        fd = os.open("blobs", DIR, dir_fd=root)
    except FileNotFoundError:
        return retained
    try:
        total = 0
        names: list[str] = []
        with os.scandir(fd) as entries:
            for entry in entries:
                _require(
                    len(names) < MAX_ROWS
                    and re.fullmatch("[a-f0-9]{64}", entry.name)
                    and (not have_log or entry.name in expected),
                    "unexpected_blob",
                )
                names.append(entry.name)
        for name in sorted(names):
            raw = _read(fd, name, min(MAX_BODY, MAX_TOTAL - total))
            total += len(raw)
            _require(hashlib.sha256(raw).hexdigest() == name, "body_digest")
            for r in expected.get(name, []):
                retained[r.receipt_id] = _verify_body(r, raw, cap)
            if not have_log:
                _screen_body(raw.decode(errors="replace"))
        return retained
    finally:
        os.close(fd)


def _metadata(raw: bytes) -> _Metadata:
    try:
        meta = _Metadata.model_validate(_json(raw))
    except (_Invalid, UnicodeError):
        raise
    except (ValueError, RecursionError) as exc:
        raise _Invalid("invalid_metadata") from exc
    for s in meta.sources:
        if "title" in s.model_fields_set:
            _require(s.title and s.title.strip() and s.title.isprintable(), "invalid_title")
        if "doi" in s.model_fields_set:
            doi = re.sub(
                r"^(?:doi:\s*|(?:https?://)?(?:dx\.)?doi\.org/)", "", (s.doi or "").strip().lower()
            )
            _require(re.fullmatch(r"10\.[0-9]{4,9}/[\x21-\x7e]+", doi), "invalid_doi")
            s.doi = doi
    return meta


def _studies(
    sources: list[_Source], rows: dict[str, ProxyReceipt]
) -> tuple[dict[str, str], list[Obj], list[list[str]]]:
    """Union DOI-linked declarations. Report the actual links, not just roots."""
    # Log order, not metadata or source-ID order, selects a page's first group.
    declared = {s.receipt_id: s.study_group_id for s in sources}
    at_url: dict[str, str] = {}
    for r in rows.values():
        if r.receipt_id in declared:
            at_url.setdefault(r.final_url, declared[r.receipt_id])
    group = {s.source_id: at_url[rows[s.receipt_id].final_url] for s in sources}
    parent = {key: key for key in group.values()}

    def find(key: str) -> str:
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    by_doi: dict[str, set[str]] = {}
    for s in sources:
        if s.doi is not None:
            by_doi.setdefault(s.doi, set()).add(group[s.source_id])
    links: list[Obj] = []
    for doi, ids in sorted(by_doi.items()):
        if len(ids) > 1:
            links.append(dict(doi=doi, declared_study_group_ids=sorted(ids)))
            roots = {find(key) for key in ids}
            smallest = min(roots)
            for root in roots:
                parent[root] = smallest
    studies = {key: find(key) for key in parent}
    titles: dict[str, set[str]] = {}
    for s in sources:
        if s.title is not None:
            title = " ".join(s.title.casefold().split())
            titles.setdefault(title, set()).add(studies[group[s.source_id]])
    hints = sorted(sorted(ids) for ids in titles.values() if len(ids) > 1)
    return studies, links, hints


def _captures(
    sources: list[_Source],
    rows: dict[str, ProxyReceipt],
    sizes: dict[str, tuple[int, bool]],
) -> tuple[list[_Source], dict[str, Obj]]:
    """Preserve each fetch, but export one canonical source per body digest."""
    by_receipt = {s.receipt_id: s for s in sources}
    by_url: dict[str, Obj] = {}
    captures: dict[str, Obj] = {}
    for seq, r in enumerate(rows.values(), 1):
        if r.receipt_id not in by_receipt:
            continue
        s = by_receipt[r.receipt_id]
        retained, truncated = sizes[r.receipt_id]
        capture: Obj = dict(
            source_id=s.source_id,
            receipt_id=r.receipt_id,
            seq=seq,
            evidence_tier=s.evidence_tier,
            source_kind=s.source_kind,
            declared_study_group_id=s.study_group_id,
            doi=s.doi,
            requested_url=r.url,
            canonical_locator=r.final_url,
            original_bytes=r.byte_length,
            retained_bytes=retained,
            truncated=truncated,
        )
        if r.final_url in by_url:
            first = by_url[r.final_url]
            first["repeat_receipts"].append(r.receipt_id)
            first["repeat_seqs"].append(seq)
            first["repeats"].append(capture)
        else:
            capture.update(repeat_receipts=[], repeat_seqs=[], repeats=[], aliases=[])
            by_url[r.final_url] = captures[s.source_id] = capture

    # A digest alone is not an alias declaration. Require explicit matching IDs,
    # not a title hint, DOI inference, or a declaration made only on a repeat.
    canonical: dict[str, _Source] = {}
    for s in sources:  # sorted by source ID
        if s.source_id not in captures:
            continue
        digest = rows[s.receipt_id].body_sha256
        if digest not in canonical:
            canonical[digest] = s
            continue
        primary = canonical[digest]
        first = captures[primary.source_id]
        alias = captures[s.source_id]
        first["aliases"].append(alias)
    return list(canonical.values()), captures


def _build(root: int, pin: str | None) -> Obj:
    _require(pin is None or re.fullmatch("[a-f0-9]{64}", pin), "invalid_head")
    log = _optional(root, "fetch_log.jsonl")
    rows = _chain(log, pin) if log is not None else {}
    successful = {key for key, r in rows.items() if 200 <= r.status_code < 300}
    raw = _optional(root, "metadata.json")
    meta = _metadata(raw) if raw is not None else None
    sources = sorted(meta.sources, key=lambda s: s.source_id) if meta else []
    ids = {s.receipt_id for s in sources}
    _require(len(ids) == len(sources) == len({s.source_id for s in sources}), "duplicate_metadata")
    _require(log is None or ids <= successful, "unexpected_metadata")
    _check_captures(rows, sources)
    sizes = _bodies(root, rows, log is not None, meta.max_stored_text_chars if meta else None)
    missing = [
        code
        for code, absent in (
            ("missing_log", log is None),
            ("missing_head", pin is None),
            ("no_sources", not successful),
            ("missing_metadata", meta is None or ids != successful),
            ("missing_blob", any(r.receipt_id not in sizes for r in rows.values())),
        )
        if absent
    ]
    if missing or meta is None:
        return dict(verdict="INCOMPLETE", findings=missing)
    manifest: list[Obj] = []
    details: list[Obj] = []
    groups: dict[str, list[str]] = {}
    canonical, captures = _captures(sources, rows, sizes)
    studies, links, hints = _studies(sources, rows)
    for s in canonical:
        r = rows[s.receipt_id]
        manifest.append(
            dict(
                source_id=s.source_id,
                source_kind=s.source_kind,
                evidence_tier=s.evidence_tier,
                canonical_locator=r.final_url,
                content_sha256=r.body_sha256,
                retrieved_at_utc=_utc(r.ts_ms),
            )
        )
        study = studies[s.study_group_id]
        group = groups.setdefault(study, [])
        group.append(s.source_id)
        details.append(
            dict(captures[s.source_id], study_group_id=study, primary_source_id=group[0])
        )
    _require(len(canonical_json_bytes(manifest)) <= LIMIT, "manifest_limit")
    return dict(
        verdict="BUILT",
        findings=[],
        manifest=manifest,
        head_chain_sha256=pin,
        max_stored_text_chars=meta.max_stored_text_chars,
        excluded_non_2xx=len(rows) - len(sources),
        truncated_2xx=sum(sizes[key][1] for key in successful),
        sources=details,
        doi_links=links,
        same_title_hints=hints,
        limit_confirmed=any(clipped for _, clipped in sizes.values()),
        groups=[
            dict(study_group_id=k, primary_source_id=v[0], alias_source_ids=v[1:])
            for k, v in sorted(groups.items())
        ],
    )


def build_corpus_manifest(bundle: Path, head_chain_sha256: str | None = None) -> Obj:
    """Validate a stable offline snapshot; never return a partial manifest."""
    try:
        with _directory(bundle) as root:
            result = _build(root, head_chain_sha256)
    except _Invalid as exc:
        result = dict(verdict="REFUSED", findings=[str(exc)])
    except UnicodeError:
        result = dict(verdict="REFUSED", findings=["invalid_encoding"])
    except OSError:
        result = dict(verdict="REFUSED", findings=["file_error"])
    except (ValueError, TypeError, OverflowError, RecursionError):
        result = dict(verdict="REFUSED", findings=["invalid_input"])
    if detect_in_object(result) is not None:
        result = dict(verdict="REFUSED", findings=["unsafe_export"])
    result["notice"] = NOTICE
    return result


def write_corpus(output: Path, result: Obj) -> None:
    """Publish once on Linux. Use a trusted parent; leave failed stages private."""
    _require(output.name not in ("", "..") and "\x00" not in output.name, "unsafe_path")
    _require(detect_in_object(result) is None, "unsafe_export")
    report = result.copy()
    manifest = report.pop("manifest", None)
    files: dict[str, bytes] = {"corpus_details.json": canonical_json_bytes(report)}
    summary = [f"# Corpus: {report['verdict']}", "", NOTICE, "", *report["findings"]]
    if manifest is not None:
        files["corpus_manifest.json"] = canonical_json_bytes(manifest)
        summary.extend(
            [
                f"Sources: {len(manifest)}",
                f"Studies: {len(report['groups'])}",
                f"Truncated texts: {report['truncated_2xx']} (all 2xx captures, including aliases and repeats)",
                f"Excluded non-2xx: {report['excluded_non_2xx']}",
            ]
        )
    files["CORPUS.md"] = ("\n".join(summary) + "\n").encode()
    _require(
        all(detect_credential(data.decode()) is None for data in files.values()), "unsafe_export"
    )
    with _directory(output.parent) as parent:
        info = os.fstat(parent)
        _require(info.st_uid == os.geteuid() and not info.st_mode & 0o022, "unsafe_parent")
        base = Path("/proc/self/fd") / str(parent)
        try:
            os.stat(output.name, dir_fd=parent, follow_symlinks=False)
        except FileNotFoundError:
            pass
        else:
            raise FileExistsError
        stage = ".corpus-" + secrets.token_hex(16)
        os.mkdir(stage, 0o700, dir_fd=parent)
        fd = os.open(stage, DIR, dir_fd=parent)
        try:
            for name, data in files.items():
                file = os.open(
                    name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=fd
                )
                with os.fdopen(file, "wb") as stream:
                    stream.write(data)
                    stream.flush()
                    os.fsync(file)
            os.fsync(fd)
            atomic_place_new(base / stage, base / output.name)
            os.fsync(parent)
        finally:
            os.close(fd)
