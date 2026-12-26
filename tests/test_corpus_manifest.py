"""Exercise the real in-memory log and a separately signed SRPS publication."""

import hashlib
import json
import os
import runpy
import sys
from pathlib import Path
from typing import Any

import pytest

from swarmlab.adapters.osint import corpus_manifest as cm
from swarmlab.adapters.osint.egress_proxy import (
    ProxyReceiptLog,
    compute_chain_sha256,
    compute_proxy_receipt_id,
)
from swarmlab.contracts.hashing import canonical_json_bytes
from swarmlab.telemetry.research_pub_verifier import verify_publication
from test_research_pub_verifier import PUB, build

type Obj = dict[str, Any]
CLI = Path(__file__).resolve().parents[1] / "scripts/build_corpus_manifest.py"
LOG = "fetch_log.jsonl"
META = "metadata.json"
FIRST = ("é" * 64 + "尾").encode()
SECOND = b"a  b\r\n" + b"c" * 58


def _write(path: Path, raw: bytes) -> None:
    path.write_bytes(raw)
    path.chmod(0o644)


def _meta(root: Path) -> Obj:
    return json.loads((root / META).read_bytes())


def _snapshot(
    root: Path,
    bodies: tuple[bytes, ...] = (FIRST, SECOND, b"not found"),
    statuses: tuple[int, ...] = (200, 299, 400),
    duplicate_url: bool = False,
    cap: int = 64,
    content_type: str = "text/plain; charset=UTF-8",
    requested: str | None = None,
    final: str | None = None,
    locators: tuple[str, ...] = (),
    ts_ms: int = 1,
) -> str:
    (root / "blobs").mkdir()
    log = ProxyReceiptLog("run", max_stored_text_chars=cap)
    sources: list[Obj] = []
    for i, (body, status) in enumerate(zip(bodies, statuses, strict=True)):
        r = log.record(
            agent_id="agent",
            url=requested or f"https://example.org/{i}",
            final_url=locators[i]
            if locators
            else final or f"https://example.org/paper/{0 if duplicate_url else i}",
            resolved_ip="192.0.2.1",
            status_code=status,
            ts_ms=i + ts_ms,
            body=body,
            content_type=content_type,
        )
        _write(root / "blobs" / r.body_sha256, body)
        if 200 <= status < 300:
            sources.append(
                dict(
                    receipt_id=r.receipt_id,
                    source_id=("z", "a", "b", "c", "d")[i],
                    study_group_id="study",
                    source_kind="preprint" if i == 0 else "journal",
                    evidence_tier="animal",
                )
            )
    _write(root / LOG, b"".join(canonical_json_bytes(r) + b"\n" for r in log.receipts))
    _write(root / META, canonical_json_bytes(dict(max_stored_text_chars=cap, sources=sources)))
    return log.head_chain_sha256


def _blob(root: Path, data: bytes) -> Path:
    return root / "blobs" / hashlib.sha256(data).hexdigest()


def test_export(tmp_path: Path) -> None:
    pin = _snapshot(tmp_path)
    result = cm.build_corpus_manifest(tmp_path, pin)
    assert result["verdict"] == "BUILT", result
    assert result["excluded_non_2xx"] == 1
    assert "refused even with a shared DOI" in result["notice"]
    assert "Example tokens in ordinary pages" in result["notice"]
    assert result["groups"] == [
        dict(study_group_id="study", primary_source_id="a", alias_source_ids=["z"])
    ]
    a, z = result["sources"]
    assert z["primary_source_id"] == "a"
    assert (z["truncated"], z["original_bytes"], z["retained_bytes"]) == (True, 131, 128)
    assert (a["truncated"], a["original_bytes"], a["retained_bytes"]) == (False, 64, 64)
    assert result["manifest"][1] == dict(
        source_id="z",
        source_kind="preprint",
        canonical_locator="https://example.org/paper/0",
        content_sha256=hashlib.sha256(FIRST).hexdigest(),
        retrieved_at_utc="1970-01-01T00:00:00.001Z",
        evidence_tier="animal",
    )
    meta = _meta(tmp_path)
    meta["sources"].reverse()
    _write(tmp_path / META, canonical_json_bytes(meta))
    assert cm.build_corpus_manifest(tmp_path, pin) == result
    out = tmp_path / "out"
    cm.write_corpus(out, result)
    assert out.stat().st_mode & 0o777 == 0o700
    assert json.loads((out / "corpus_details.json").read_bytes())["sources"] == [a, z]
    assert "Truncated texts: 1" in (out / "CORPUS.md").read_text()
    _verify_export(tmp_path, out, ("a", "z"))
    meta["sources"][0]["study_group_id"] = "other"
    _write(tmp_path / META, canonical_json_bytes(meta))
    assert len(cm.build_corpus_manifest(tmp_path, pin)["groups"]) == 2


def _verify_export(tmp_path: Path, out: Path, source_ids: tuple[str, ...]) -> None:
    bundle = tmp_path / "publication"
    bundle.mkdir()
    data: Obj = {
        "corpus_manifest.json": (out / "corpus_manifest.json").read_bytes(),
        "anti_slop_audit.json": [
            dict(
                source_id=i,
                phantom_citations_found=0,
                stat_inconsistency_flags=[],
                ablation_present=False,
                replication_status="unverified",
                slop_verdict="warn",
            )
            for i in source_ids
        ],
        "claim_graph.json": [
            dict(
                claim_id="claim",
                statement="Test",
                status="provisional",
                highest_evidence_tier="animal",
                supporting_source_ids=[source_ids[0]],
                contradicting_source_ids=[],
                confounders=[],
                boundary_conditions=[],
            )
        ],
        "dead_end_ledger.json": [],
        "report.md": "# Test",
    }
    build(bundle, data)
    for file in bundle.iterdir():
        file.chmod(0o644)
    assert verify_publication(bundle, PUB.public_key)["verdict"] == "VERIFIED_PUBLICATION"


@pytest.mark.parametrize(
    "fault",
    [
        "link",
        "inconsistent_link",
        "receipt",
        "run",
        "raw_text_sha256",
        "normalized_text_sha256",
        "byte_length",
        "missing",
        "extra",
        "chain",
        "ts_ms",
        "url",
        "final_url",
        "content_type",
        "unknown_charset",
    ],
)
def test_resealed_faults(tmp_path: Path, fault: str) -> None:
    _snapshot(tmp_path)
    lines = (tmp_path / LOG).read_bytes().splitlines()
    r: Obj = json.loads(lines.pop())
    del r["chain_sha256"], r["receipt_id"]
    if fault in ("link", "inconsistent_link"):
        r["prev_chain_sha256"] = "1" * 64
    elif fault == "run":
        r["run_id"] = "other"
    elif fault in ("raw_text_sha256", "normalized_text_sha256"):
        r[fault] = "0" * 64
    elif fault == "byte_length":
        r[fault] += 1
    elif fault == "ts_ms":
        r[fault] = 2**60
    elif fault == "url":
        r[fault] = "https://example.org/?password=" + "sensitive-canary"
    elif fault == "final_url":
        r[fault] += "\x1b[31m"
    elif fault == "unknown_charset":
        r["content_type"] = "text/html; charset=unknown-test-codec"
    elif fault == "content_type":
        r[fault] = "text/plain; charset=utf-16-le"
    if fault == "missing":
        r["content_type"] = ""
    r["receipt_id"] = "0" * 64 if fault == "receipt" else compute_proxy_receipt_id(**r)

    if fault == "extra":
        r["seq"] = 3
    pin = "1" * 64 if fault == "chain" else compute_chain_sha256(r["prev_chain_sha256"], r)
    if fault == "inconsistent_link":
        pin = compute_chain_sha256(json.loads(lines[-1])["chain_sha256"], r)
    if fault == "missing":
        del r["content_type"]
    r["chain_sha256"] = pin
    _write(tmp_path / LOG, b"\n".join([*lines, canonical_json_bytes(r)]))
    result = cm.build_corpus_manifest(tmp_path, pin)
    assert result["verdict"] == "REFUSED"
    if fault == "unknown_charset":
        assert result["findings"] == ["invalid_encoding"]
    assert "sensitive-canary" not in str(result)


@pytest.mark.parametrize(
    "fault",
    [
        "cut",
        "reorder",
        "wrong_head",
        "bad_pin",
        "replay",
        "body",
        "duplicate_key",
        "blank",
        "bool",
        "float",
    ],
)
def test_tamper(tmp_path: Path, fault: str) -> None:
    pin = _snapshot(tmp_path)
    lines = (tmp_path / LOG).read_bytes().splitlines()
    if fault == "cut":
        lines.pop()
        _blob(tmp_path, b"not found").unlink()
        _write(tmp_path / LOG, b"\n".join(lines))
        assert cm.build_corpus_manifest(tmp_path)["verdict"] == "INCOMPLETE"
    elif fault == "reorder":
        lines.reverse()
    elif fault == "replay":
        lines.append(lines[-1])
    elif fault == "wrong_head":
        pin = "a" * 64
    elif fault == "bad_pin":
        pin = ""
    elif fault == "body":
        _write(_blob(tmp_path, FIRST), FIRST[:-3] + b"xyz")
    elif fault == "duplicate_key":
        lines[0] = b'{"ts_ms":1,' + lines[0][1:]
    elif fault == "blank":
        lines.insert(0, b"")
    else:
        lines[0] = lines[0].replace(
            b'"ts_ms":1', b'"ts_ms":true' if fault == "bool" else b'"ts_ms":1.00000000000000001'
        )
    _write(tmp_path / LOG, b"\n".join(lines) + b"\n")
    assert cm.build_corpus_manifest(tmp_path, pin)["verdict"] == "REFUSED"


@pytest.mark.parametrize("fault", ["locator", "digest", "secret", "nul"])
def test_bad_sources(tmp_path: Path, fault: str) -> None:
    second = {
        "secret": b"x" * 64 + b" Bearer " + b"sensitive-canary",
        "nul": b"x\x00y",
        "digest": FIRST,
        "locator": SECOND,
    }[fault]
    pin = _snapshot(tmp_path, (FIRST, second), (200, 200), fault == "locator")
    if fault == "digest":
        meta = _meta(tmp_path)
        meta["sources"][1]["study_group_id"] = "not-linked"
        _write(tmp_path / META, canonical_json_bytes(meta))
    assert cm.build_corpus_manifest(tmp_path, pin)["verdict"] == "REFUSED"


@pytest.mark.parametrize("status", [199, 300, 399, 400, 599])
def test_no_sources(tmp_path: Path, status: int) -> None:
    pin = _snapshot(tmp_path, (b"error",), (status,))
    assert cm.build_corpus_manifest(tmp_path, pin)["verdict"] == "INCOMPLETE"


@pytest.mark.parametrize(
    "value",
    [
        b"NaN",
        b"Infinity",
        b"1e999",
        b"true",
        b"64.000000000000000001",
        b"63",
        b"65",
        b"10000001",
        b"null",
        b"[" * 1500 + b"]" * 1500,
        b'64,"max_stored_text_chars":64',
    ],
)
def test_cap(tmp_path: Path, value: bytes) -> None:
    pin = _snapshot(tmp_path)
    _write(tmp_path / META, (tmp_path / META).read_bytes().replace(b":64,", b":" + value + b","))
    assert cm.build_corpus_manifest(tmp_path, pin)["verdict"] == "REFUSED"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("source_id", "a"),
        ("doi", " "),
        ("doi", None),
        ("doi", "10.123/x"),
        ("doi", "10.1000/"),
        ("title", None),
        ("title", "  "),
        ("title", "control\n"),
        ("study_group_id", ""),
        ("source_kind", "unknown"),
        ("evidence_tier", False),
        ("receipt_id", "f" * 64),
        ("extra", None),
        ("source_id", "\x1b"),
        ("source_id", "password=" + "sensitive-canary"),
    ],
)
def test_metadata(tmp_path: Path, field: str, value: object) -> None:
    pin = _snapshot(tmp_path)
    meta = _meta(tmp_path)
    meta["sources"][0][field] = value
    _write(tmp_path / META, canonical_json_bytes(meta))
    assert cm.build_corpus_manifest(tmp_path, pin)["verdict"] == "REFUSED"


@pytest.mark.parametrize("missing", [LOG, META, "blob", "row", "head"])
def test_worst_finding(tmp_path: Path, missing: str) -> None:
    pin: str | None = _snapshot(tmp_path)
    if missing == "head":
        pin = None
    elif missing == "row":
        meta = _meta(tmp_path)
        meta["sources"].pop()
        _write(tmp_path / META, canonical_json_bytes(meta))
    elif missing == "blob":
        _blob(tmp_path, FIRST).unlink()
    else:
        (tmp_path / missing).unlink()
    result = cm.build_corpus_manifest(tmp_path, pin)
    assert result["verdict"] == "INCOMPLETE" and "manifest" not in result
    _write(_blob(tmp_path, SECOND), b"changed")
    assert cm.build_corpus_manifest(tmp_path, pin)["verdict"] == "REFUSED"


@pytest.mark.parametrize(
    "fault",
    ["fifo", "symlink", "dir", "unsafe_mode", "blob_link", "ancestor", "parent", "blobs", "other"],
)
def test_unsafe(tmp_path: Path, fault: str, monkeypatch: pytest.MonkeyPatch) -> None:
    pin = _snapshot(tmp_path)
    root = tmp_path
    if fault == "ancestor":
        root = tmp_path / "link"
        root.symlink_to(tmp_path)
    elif fault == "parent":
        root = tmp_path / ".." / tmp_path.name
    elif fault == "blobs":
        (root / "blobs").rename(root / "old")
        (root / "blobs").symlink_to(root / "old")
    elif fault == "other":
        _write(root / "blobs" / "other", b"")
    elif fault == "unsafe_mode":
        (root / META).chmod(0o664)
    else:
        path = _blob(root, FIRST) if fault == "blob_link" else root / LOG
        path.rename(root / "old")
        if fault == "fifo":
            os.mkfifo(path)
            real_open = os.open

            def nonblocking(name: str, flags: int, *, dir_fd: int | None = None) -> int:
                if name == LOG:
                    assert flags & os.O_NONBLOCK, "the fixture would hang without O_NONBLOCK"
                return real_open(name, flags, dir_fd=dir_fd)

            monkeypatch.setattr(os, "open", nonblocking)
        elif fault == "dir":
            path.mkdir()
        else:
            path.symlink_to(root / "old")
    result = cm.build_corpus_manifest(root, pin)
    assert result["verdict"] == "REFUSED"
    if fault == "fifo":
        assert result["findings"] == ["unsafe_file"]


def test_limits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pin = _snapshot(tmp_path, (FIRST, SECOND), (200, 201), cap=10_000_000)
    raw = (tmp_path / META).read_bytes()
    _write(tmp_path / META, raw.ljust(cm.LIMIT))
    with monkeypatch.context() as m:
        m.setattr(cm, "MAX_ROWS", 2)
        m.setattr(cm, "MAX_BODY", len(FIRST))
        m.setattr(cm, "MAX_TOTAL", len(FIRST) + len(SECOND))
        assert cm.build_corpus_manifest(tmp_path, pin)["verdict"] == "BUILT"
        for key in ("MAX_ROWS", "MAX_BODY", "MAX_TOTAL"):
            with monkeypatch.context() as change:
                change.setattr(cm, key, getattr(cm, key) - 1)
                assert cm.build_corpus_manifest(tmp_path, pin)["verdict"] == "REFUSED"
    _write(tmp_path / META, raw.ljust(cm.LIMIT + 1))
    assert cm.build_corpus_manifest(tmp_path, pin)["verdict"] == "REFUSED"


def test_atomic_race(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    result = cm.build_corpus_manifest(tmp_path, _snapshot(tmp_path))
    out = tmp_path / "out"
    real = cm.atomic_place_new

    def race(stage: Path, target: Path) -> None:
        assert not out.exists() and len(list(stage.iterdir())) == 3
        out.mkdir()
        real(stage, target)

    monkeypatch.setattr(cm, "atomic_place_new", race)
    with pytest.raises(FileExistsError):
        cm.write_corpus(out, result)
    assert not list(out.iterdir())
    link = tmp_path / "link"
    link.symlink_to(tmp_path)
    with pytest.raises(OSError):
        cm.write_corpus(link / "new", result)
    assert not (tmp_path / "new").exists()


def test_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir("/")
    monkeypatch.setattr(sys, "path", sys.path.copy())

    def run(*args: str) -> int:
        monkeypatch.setattr(sys, "argv", [str(CLI), *args])
        with pytest.raises(SystemExit) as info:
            runpy.run_path(str(CLI), run_name="__main__")
        return int(str(info.value.code))

    pin = _snapshot(tmp_path)
    assert run("--help") == 0
    help_text = " ".join(capsys.readouterr().out.split())
    assert all(
        term in help_text
        for term in (
            "Unsigned",
            "?code=",
            "password assignments",
            "HEAD",
            "--out-dir",
            "even with a shared DOI",
            "Example tokens in ordinary pages",
        )
    )
    assert run("--bad=Canary\x1b") == 4
    args = (str(tmp_path), "--head-chain-sha256", pin, "--out-dir")
    out = tmp_path / "new"
    assert run(*args, str(out)) == 0
    original = (out / "corpus_manifest.json").read_bytes()
    assert run(*args, str(out)) == 4
    assert (out / "corpus_manifest.json").read_bytes() == original
    assert run(str(tmp_path), "--out-dir", str(tmp_path / "partial")) == 2
    assert not (tmp_path / "partial/corpus_manifest.json").exists()
    _write(tmp_path / LOG, b"Canary\x1b")
    assert run(*args, str(tmp_path / "bad")) == 1
    captured = capsys.readouterr()
    assert captured.out == "BUILT\nINCOMPLETE\nREFUSED\n"
    for text in (captured.err, (tmp_path / "bad/CORPUS.md").read_text()):
        assert "Canary" not in text and "\x1b" not in text


def test_failed_receipt_metadata_and_duplicate_mapping(tmp_path: Path) -> None:
    pin = _snapshot(tmp_path)
    rows = (tmp_path / LOG).read_bytes().splitlines()
    meta = _meta(tmp_path)
    for index in (0, 2):
        meta["sources"][1]["receipt_id"] = json.loads(rows[index])["receipt_id"]
        _write(tmp_path / META, canonical_json_bytes(meta))
        assert cm.build_corpus_manifest(tmp_path, pin)["verdict"] == "REFUSED"


def test_log_secret_without_metadata(tmp_path: Path) -> None:
    _snapshot(tmp_path)
    rows = (tmp_path / LOG).read_bytes().splitlines()
    r: Obj = json.loads(rows.pop())
    del r["receipt_id"], r["chain_sha256"]
    r["agent_id"] = "password=" + "sensitive-canary"
    r["receipt_id"] = compute_proxy_receipt_id(**r)
    pin = compute_chain_sha256(r["prev_chain_sha256"], r)
    r["chain_sha256"] = pin
    _write(tmp_path / LOG, b"\n".join([*rows, canonical_json_bytes(r)]))
    (tmp_path / META).unlink()
    assert cm.build_corpus_manifest(tmp_path, pin)["verdict"] == "REFUSED"


def test_no_manifest_for_empty_log(tmp_path: Path) -> None:
    pin = _snapshot(tmp_path, (), ())
    assert cm.build_corpus_manifest(tmp_path, pin)["verdict"] == "INCOMPLETE"
    assert cm.build_corpus_manifest(tmp_path, "a" * 64)["verdict"] == "REFUSED"


def test_existing_empty_target(tmp_path: Path) -> None:
    result = cm.build_corpus_manifest(tmp_path, _snapshot(tmp_path))
    out = tmp_path / "existing"
    out.mkdir()
    before = out.stat()
    with pytest.raises(FileExistsError):
        cm.write_corpus(out, result)
    assert out.stat().st_ino == before.st_ino and not list(out.iterdir())


@pytest.mark.parametrize("failure", [1, 2, 3, 4])
def test_sync_failure_before_placement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: int
) -> None:
    result = cm.build_corpus_manifest(tmp_path, _snapshot(tmp_path))
    out = tmp_path / "report"
    sync = os.fsync
    calls = 0

    def fail_sync(fd: int) -> None:
        nonlocal calls
        calls += 1
        assert not out.exists()
        if calls == failure:
            raise OSError("injected sync failure")
        sync(fd)

    monkeypatch.setattr(os, "fsync", fail_sync)
    with pytest.raises(OSError, match="injected sync failure"):
        cm.write_corpus(out, result)
    assert not out.exists()
    assert {p.name for p in tmp_path.iterdir() if not p.name.startswith(".")} == {
        LOG,
        META,
        "blobs",
    }
    (stage,) = tmp_path.glob(".corpus-*")
    assert stage.stat().st_mode & 0o777 == 0o700


@pytest.mark.parametrize(
    ("charset", "body", "text"),
    [
        ("Shift_JIS", "研究".encode("shift_jis"), "研究"),
        ("gb2312", "研究".encode("gb2312"), "研究"),
        ("us-ascii", b"hello", "hello"),
        ("UTF-8", b"z\x96", "z\ufffd"),
        ("ISO-8859-1", b"\xe9" * 65, "é" * 65),
    ],
)
def test_replay_charset(tmp_path: Path, charset: str, body: bytes, text: str) -> None:
    pin = _snapshot(tmp_path, (body,), (200,), content_type=f"text/html; charset={charset}")
    result = cm.build_corpus_manifest(tmp_path, pin)
    assert result["verdict"] == "BUILT"
    src = result["sources"][0]
    assert src["retained_bytes"] == len(text[:64].encode())
    assert src["original_bytes"] == len(body)
    assert src["truncated"] == result["limit_confirmed"] == (len(text) > 64)


@pytest.mark.parametrize(
    ("kind", "body", "status"),
    [
        ("image/png", b"\x89PNG\x00", 500),
        ("text/html; charset=latin1", b"\xe9", 404),
        ("application/pdf", b"%PDF-1.7\n%\xe2\xe3\xcf\xd3\nstream\x00\x01", 200),
    ],
)
def test_mixed_log(tmp_path: Path, kind: str, body: bytes, status: int) -> None:
    pin = _snapshot(tmp_path, (b"paper", body), (200, status), content_type=kind)
    result = cm.build_corpus_manifest(tmp_path, pin)
    assert result["verdict"] == "BUILT" and result["excluded_non_2xx"] == int(status >= 400)
    if kind == "application/pdf":
        source = result["sources"][0]
        assert source["retained_bytes"] > source["original_bytes"] and not source["truncated"]


def test_prose_notice_and_redirect(tmp_path: Path) -> None:
    body = (
        b"Each token: a subword unit. Password: users choose weak ones. password=" + b"canary-value"
    )
    pin = _snapshot(tmp_path, (body,), (200,), cap=999)
    meta = _meta(tmp_path)
    meta["max_stored_text_chars"] = 1000
    _write(tmp_path / META, canonical_json_bytes(meta))
    result = cm.build_corpus_manifest(tmp_path, pin)
    assert result["verdict"] == "BUILT" and not result["limit_confirmed"]
    assert result["sources"][0]["requested_url"] == "https://example.org/0"
    assert result["manifest"][0]["canonical_locator"] == "https://example.org/paper/0"
    assert "canary-value" not in str(result)
    out = tmp_path / "published"
    cm.write_corpus(out, result)
    assert result["notice"] in (out / "CORPUS.md").read_text()
    for term in ("password assignments", "?code=", "HEAD", "HTTP method", "Only clipping"):
        assert term in result["notice"]


@pytest.mark.parametrize(
    "url",
    [
        "ftp://example.org/x",
        "https:///x",
        "https://example.org/a b",
        "https://example.org/a\x1b",
        *[
            "https://example.org/" + suffix
            for suffix in (
                "p?Signature=abc",
                "p?key=article-12",
                "p?X-Goog-Signature=ab12",
                "p;jsessionid=A1B2",
                "p?ticket=ST-1",
                "token%3Dabcd",
                "?st=x&sharedkey=abcd1234",
                "?u=https%3A%2F%2Fa%3Ab%40h.org",
                "?u=foo%3Abar%40",
            )
        ],
    ],
)
@pytest.mark.parametrize("requested", [True, False])
def test_locator(tmp_path: Path, url: str, requested: bool) -> None:
    pin = _snapshot(
        tmp_path,
        (b"x",),
        (200,),
        requested=url if requested else None,
        final=None if requested else url,
    )
    result = cm.build_corpus_manifest(tmp_path, pin)
    assert result["verdict"] == "REFUSED" and url not in str(result)


@pytest.mark.parametrize("suffix", ["?q=signature", "tokens/intro", "?page=2"])
def test_ordinary_locator(tmp_path: Path, suffix: str) -> None:
    pin = _snapshot(tmp_path, (b"x",), (200,), final="https://example.org/" + suffix)
    assert cm.build_corpus_manifest(tmp_path, pin)["verdict"] == "BUILT"


def test_doi_links_and_title_hints(tmp_path: Path) -> None:
    pin = _snapshot(tmp_path, (b"0", b"1", b"2", b"3", b"4"), (200,) * 5)
    meta = _meta(tmp_path)
    rows = meta["sources"]
    for row, group, doi in zip(
        rows,
        ["g9", "g5", "g5", "g1", "g0"],
        ["10.1000/A", "https://dx.doi.org/10.1000/a", "DOI: 10.2000/b", "doi.org/10.2000/B", None],
        strict=True,
    ):
        row["study_group_id"] = group
        if doi:
            row["doi"] = doi
    rows[0]["title"] = "Shared  Title"
    rows[-1]["title"] = " shared title "
    _write(tmp_path / META, canonical_json_bytes(meta))
    result = cm.build_corpus_manifest(tmp_path, pin)
    assert result["groups"] == [
        dict(study_group_id="g0", primary_source_id="d", alias_source_ids=[]),
        dict(study_group_id="g1", primary_source_id="a", alias_source_ids=["b", "c", "z"]),
    ]
    assert result["sources"][-1]["declared_study_group_id"] == "g9"
    assert result["sources"][-1]["study_group_id"] == "g1"
    assert result["doi_links"] == [
        dict(doi="10.1000/a", declared_study_group_ids=["g5", "g9"]),
        dict(doi="10.2000/b", declared_study_group_ids=["g1", "g5"]),
    ]
    assert result["same_title_hints"] == [["g0", "g1"]]
    rows.reverse()
    _write(tmp_path / META, canonical_json_bytes(meta))
    assert result == cm.build_corpus_manifest(tmp_path, pin)


@pytest.mark.parametrize("not_modified", [b"paper", b""])
def test_304_not_source_or_duplicate(tmp_path: Path, not_modified: bytes) -> None:
    pin = _snapshot(tmp_path, (b"paper", not_modified), (200, 304), duplicate_url=True)
    assert cm.build_corpus_manifest(tmp_path, pin)["verdict"] == "BUILT"
    meta = _meta(tmp_path)
    last = json.loads((tmp_path / LOG).read_bytes().splitlines()[-1])
    meta["sources"].append(
        dict(meta["sources"][0], source_id="other", receipt_id=last["receipt_id"])
    )
    _write(tmp_path / META, canonical_json_bytes(meta))
    assert cm.build_corpus_manifest(tmp_path, pin)["findings"] == ["unexpected_metadata"]


@pytest.mark.parametrize("locator", [True, False])
def test_repeat_lines(tmp_path: Path, locator: bool) -> None:
    pin = _snapshot(
        tmp_path,
        (b"", b"error", b"get" if locator else b""),
        (200, 404, 200),
        duplicate_url=locator,
    )
    meta = _meta(tmp_path)
    meta["sources"][1]["study_group_id"] = "other"
    _write(tmp_path / META, canonical_json_bytes(meta))
    code = "conflicting_capture" if locator else "unlinked_content"
    assert cm.build_corpus_manifest(tmp_path, pin)["findings"] == [f"{code}: lines 1 and 3"]
    _blob(tmp_path, b"").unlink()
    assert cm.build_corpus_manifest(tmp_path)["findings"] == [f"{code}: lines 1 and 3"]


def test_failed_blob_and_extra_blob(tmp_path: Path) -> None:
    pin = _snapshot(tmp_path)
    _blob(tmp_path, b"not found").unlink()
    assert cm.build_corpus_manifest(tmp_path, pin)["findings"] == ["missing_blob"]
    _write(_blob(tmp_path, b"extra"), b"extra")
    assert cm.build_corpus_manifest(tmp_path, pin)["findings"] == ["unexpected_blob"]


def test_unsafe_parent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    result = cm.build_corpus_manifest(tmp_path, _snapshot(tmp_path))
    parent = tmp_path / "parent"
    parent.mkdir()
    parent.chmod(0o777)
    with pytest.raises(ValueError, match="unsafe_parent"):
        cm.write_corpus(parent / "out", result)
    parent.chmod(0o700)
    monkeypatch.setattr(os, "geteuid", lambda: -1)
    with pytest.raises(ValueError, match="unsafe_parent"):
        cm.write_corpus(parent / "out", result)
    assert not list(parent.iterdir())


def test_error_codes(tmp_path: Path) -> None:
    pin = _snapshot(tmp_path)
    for raw, code in ((b"{", "invalid_metadata"), (b"\xff", "invalid_encoding")):
        _write(tmp_path / META, raw)
        assert cm.build_corpus_manifest(tmp_path, pin)["findings"] == [code]
    (tmp_path / META).unlink()
    (tmp_path / META).symlink_to(tmp_path / LOG)
    assert cm.build_corpus_manifest(tmp_path, pin)["findings"] == ["file_error"]


def test_missing_large_blob_limits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pin = _snapshot(tmp_path, (FIRST, SECOND), (200, 200))
    _blob(tmp_path, FIRST).unlink()
    monkeypatch.setattr(cm, "MAX_BODY", len(FIRST) - 1)
    assert cm.build_corpus_manifest(tmp_path, pin)["findings"] == ["body_limit"]
    monkeypatch.setattr(cm, "MAX_BODY", len(FIRST))
    monkeypatch.setattr(cm, "MAX_TOTAL", len(FIRST) + len(SECOND) - 1)
    assert cm.build_corpus_manifest(tmp_path, pin)["findings"] == ["total_limit"]


def test_manifest_limit_and_exact_ms(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pin = _snapshot(tmp_path, (FIRST,), (200,), ts_ms=253402300799999)
    result = cm.build_corpus_manifest(tmp_path, pin)
    assert result["manifest"][0]["retrieved_at_utc"] == "9999-12-31T23:59:59.999Z"
    size = len(canonical_json_bytes(result["manifest"]))
    monkeypatch.setattr(cm, "LIMIT", size)
    assert cm.build_corpus_manifest(tmp_path, pin)["verdict"] == "BUILT"
    monkeypatch.setattr(cm, "LIMIT", size - 1)
    assert cm.build_corpus_manifest(tmp_path, pin)["findings"] == ["manifest_limit"]


@pytest.mark.parametrize("body", [b"", b"paper"])
def test_identical_refetch(tmp_path: Path, body: bytes) -> None:
    pin = _snapshot(
        tmp_path, (body, b"error", body, body), (200, 404, 200, 200), duplicate_url=True
    )
    meta = _meta(tmp_path)
    meta["sources"][1]["study_group_id"] = "later"
    meta["sources"].reverse()
    _write(tmp_path / META, canonical_json_bytes(meta))
    result = cm.build_corpus_manifest(tmp_path, pin)
    assert result["verdict"] == "BUILT"
    (item,) = result["sources"]
    assert item["seq"] == 1 and item["source_id"] == "z"
    assert item["repeat_seqs"] == [3, 4]
    assert item["repeat_receipts"] == [
        record["receipt_id"] for record in reversed(meta["sources"][:2])
    ]
    assert item["aliases"] == []
    assert [s["source_id"] for s in result["manifest"]] == ["z"]
    assert len(result["groups"]) == 1
    out = tmp_path / "published"
    cm.write_corpus(out, result)
    _verify_export(tmp_path, out, ("z",))


@pytest.mark.parametrize("body", [b"", b"paper"])
def test_linked_alias_with_repeats(tmp_path: Path, body: bytes) -> None:
    doi = "https://doi.org/10.1234/study"
    page = "https://example.org/paper"
    pin = _snapshot(tmp_path, (body, body, body, body), (200,) * 4, locators=(doi, page, doi, page))
    meta = _meta(tmp_path)
    meta["sources"][0].update(evidence_tier="rct", source_kind="blog")
    meta["sources"][2].update(evidence_tier="mechanistic", source_kind="paper")
    _write(tmp_path / META, canonical_json_bytes(meta))
    result = cm.build_corpus_manifest(tmp_path, pin)
    assert result["verdict"] == "BUILT"
    (item,) = result["sources"]
    assert item["source_id"] == "a" and item["repeat_seqs"] == [4]
    (alias,) = item["aliases"]
    (repeat,) = alias["repeats"]
    assert (alias["evidence_tier"], alias["source_kind"]) == ("rct", "blog")
    assert (repeat["evidence_tier"], repeat["source_kind"]) == ("mechanistic", "paper")
    assert (item["evidence_tier"], item["source_kind"]) == ("animal", "journal")
    assert (
        alias["source_id"] == "z"
        and alias["canonical_locator"] == doi
        and alias["repeat_seqs"] == [3]
    )
    assert result["groups"][0]["alias_source_ids"] == []
    (export,) = result["manifest"]
    assert (
        export["canonical_locator"] == page
        and export["content_sha256"] == hashlib.sha256(body).hexdigest()
    )
    out = tmp_path / "published"
    cm.write_corpus(out, result)
    _verify_export(tmp_path, out, ("a",))
    meta = _meta(tmp_path)
    meta["sources"][0]["study_group_id"] = "different"
    meta["sources"][0]["doi"] = meta["sources"][1]["doi"] = "10.1000/x"
    _write(tmp_path / META, canonical_json_bytes(meta))
    assert cm.build_corpus_manifest(tmp_path, pin)["findings"] == [
        "unlinked_content: lines 1 and 2"
    ]


@pytest.mark.parametrize(
    "token",
    [
        b"Bearer " + b"x" * 16,
        b"\nX-API-Key: " + b"x" * 16,
        b"sk" + b"-" + b"x" * 20,
        b"gh" + b"p_" + b"x" * 20,
        b"-----BEGIN " + b"PRIVATE KEY-----",
        b"ey" + b"Jabc.def.ghi",
    ],
)
def test_structured_tokens_after_clip(tmp_path: Path, token: bytes) -> None:
    pin = _snapshot(tmp_path, (b"paper", b"x" * 64 + b" " + token), (200, 404))
    assert cm.build_corpus_manifest(tmp_path, pin)["findings"] == ["unsafe_body"]


def test_full_scan_metadata_and_outputs(tmp_path: Path) -> None:
    pin = _snapshot(tmp_path)
    clean = cm.build_corpus_manifest(tmp_path, pin)
    assert clean["verdict"] == "BUILT"
    assignment = "password=" + "sensitive-canary"
    meta = _meta(tmp_path)
    meta["sources"][0]["title"] = assignment
    _write(tmp_path / META, canonical_json_bytes(meta))
    assert cm.build_corpus_manifest(tmp_path, pin)["findings"] == ["credential_detected"]
    for target in (clean["manifest"][0], clean["sources"][0], clean):
        target["test"] = assignment
        with pytest.raises(ValueError, match="unsafe_export"):
            cm.write_corpus(tmp_path / "unsafe", clean)
        del target["test"]
    assert not (tmp_path / "unsafe").exists()


def test_review_repeat_doi_and_join_order(tmp_path: Path) -> None:
    urls = tuple(f"https://example.org/{p}" for p in "aabcd")
    pin = _snapshot(tmp_path, (b"1", b"1", b"2", b"3", b"4"), (200,) * 5, locators=urls)
    meta = _meta(tmp_path)
    for row, group, doi in zip(
        meta["sources"],
        ["g5", "g5", "g1", "g5", "g9"],
        [None, "10.1000/a", "10.1000/a", "10.1000/b", "10.1000/b"],
        strict=True,
    ):
        row["study_group_id"] = group
        if doi:
            row["doi"] = doi
    _write(tmp_path / META, canonical_json_bytes(meta))
    result = cm.build_corpus_manifest(tmp_path, pin)
    assert [g["study_group_id"] for g in result["groups"]] == ["g1"]
    assert result["excluded_non_2xx"] == 0
    assert [r["seq"] for r in result["sources"][-1]["repeats"]] == [2]


def test_missing_log_still_scans_bodies(tmp_path: Path) -> None:
    pin = _snapshot(tmp_path)
    (tmp_path / LOG).unlink()
    assert cm.build_corpus_manifest(tmp_path, pin)["verdict"] == "INCOMPLETE"
    token = b"Bearer " + b"x" * 20
    _write(_blob(tmp_path, token), token)
    result = cm.build_corpus_manifest(tmp_path, pin)
    assert result["verdict"] == "REFUSED" and result["findings"] == ["unsafe_body"]


@pytest.mark.parametrize(
    ("body", "verdict", "finding"),
    [
        (b"X-API-Key: " + b"x" * 16, "REFUSED", "unsafe_body"),
        (b"intro\r\n\tapi-key:" + b"x" * 16 + b"\r\nend", "REFUSED", "unsafe_body"),
        (b"\xff\nX-API-Key: " + b"x" * 16, "REFUSED", "unsafe_body"),
        (b"Send the X-API-Key: header with each request.", "INCOMPLETE", "missing_log"),
    ],
)
def test_missing_log_screens_api_key_headers(
    tmp_path: Path, body: bytes, verdict: str, finding: str
) -> None:
    pin = _snapshot(tmp_path)
    (tmp_path / LOG).unlink()
    _write(_blob(tmp_path, body), body)
    result = cm.build_corpus_manifest(tmp_path, pin)
    assert result["verdict"] == verdict and finding in result["findings"]
    assert "manifest" not in result
    out = tmp_path / "out"
    cm.write_corpus(out, result)
    assert not (out / "corpus_manifest.json").exists()
    assert all(b"x" * 16 not in file.read_bytes() for file in out.iterdir())


def test_repeat_title_uses_first_group(tmp_path: Path) -> None:
    urls = tuple(f"https://example.org/{p}" for p in "aac")
    pin = _snapshot(tmp_path, (b"1", b"1", b"2"), (200,) * 3, locators=urls)
    meta = _meta(tmp_path)
    first, repeat, other = meta["sources"]
    first["study_group_id"] = "g5"
    repeat.update(study_group_id="g0", title="Shared Title")
    other.update(study_group_id="g9", title="shared title")
    meta["sources"].reverse()
    _write(tmp_path / META, canonical_json_bytes(meta))
    result = cm.build_corpus_manifest(tmp_path, pin)
    assert result["same_title_hints"] == [["g5", "g9"]]
    repeat["doi"] = other["doi"] = "10.1000/x"
    _write(tmp_path / META, canonical_json_bytes(meta))
    result = cm.build_corpus_manifest(tmp_path, pin)
    assert result["doi_links"] == [dict(doi="10.1000/x", declared_study_group_ids=["g5", "g9"])]
    assert result["same_title_hints"] == []
    assert result["sources"][-1]["repeats"][0]["declared_study_group_id"] == "g0"


def test_truncated_count_includes_aliases_and_repeats(tmp_path: Path) -> None:
    urls = tuple(f"https://example.org/{p}" for p in "aabc")
    pin = _snapshot(tmp_path, (FIRST,) * 4, (200, 200, 200, 404), locators=urls)
    result = cm.build_corpus_manifest(tmp_path, pin)
    assert len(result["manifest"]) == 1 and result["excluded_non_2xx"] == 1
    out = tmp_path / "out"
    cm.write_corpus(out, result)
    assert "Truncated texts: 3 (all 2xx captures" in (out / "CORPUS.md").read_text()
