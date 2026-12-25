"""Independent test-only review signer over real signed SRPS publications."""

import hashlib
import json
import os
import runpy
import stat
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from swarmlab.contracts import canonical_json_bytes
from swarmlab.contracts.ed25519 import Ed25519KeyPair, keypair_from_seed
from swarmlab.telemetry import peer_review_attestation as peer
from swarmlab.telemetry.research_pub_verifier import MANIFEST, WITNESS, verify_publication
from test_arena_board_verifier import KEY, _entry
from test_research_pub_verifier import NOW, PUB, build
from test_research_pub_verifier import data as data

type Obj = dict[str, Any]
CLI = Path(__file__).resolve().parents[1] / "scripts/verify_peer_review.py"
A, B, C = (keypair_from_seed(bytes([i]) * 32) for i in (73, 74, 75))
PINS = (A.public_key, B.public_key)
WITNESSES = (KEY.public_key,)
DOMAIN = b"swarmlab:srps-peer-review:v1\0"


@pytest.fixture
def bundle(tmp_path: Path, data: Obj) -> Path:
    root = tmp_path / "bundle"
    root.mkdir()
    build(root, data)
    assert verify_publication(root, PUB.public_key)["verdict"] == "VERIFIED_PUBLICATION"
    return root


def review(
    root: Path,
    name: str = "r",
    signer: Ed25519KeyPair = A,
    *,
    domain: bytes = DOMAIN,
    **changes: Any,
) -> Path:
    row: Obj = dict(
        schema="swarmlab:srps-peer-review:v1",
        review_id=name,
        publication_id="p",
        manifest_sha256=hashlib.sha256((root / MANIFEST).read_bytes()).hexdigest(),
        reviewed_at_utc="2026-12-24T00:00:00.000001Z",
        reviewer_pubkey_hex=signer.public_key.hex(),
        verdict="ENDORSED",
        text="I read the report.",
    )
    row.update(changes)
    row["signature_hex"] = signer.sign(domain + canonical_json_bytes(row)).hex()
    path = root.parent / name
    path.write_bytes(canonical_json_bytes(row))
    return path


def check(
    root: Path,
    *reviews: Path,
    pins: tuple[bytes, ...] = PINS,
    witnesses: tuple[bytes, ...] = WITNESSES,
) -> Obj:
    return peer.verify_peer_reviews(
        root, PUB.public_key, reviews, reviewer_keys=pins, witness_keys=witnesses
    )


@pytest.mark.parametrize(
    ("votes", "expected"),
    [
        ("", "UNREVIEWED"),
        ("E", "ENDORSED"),
        ("R", "REPLICATED"),
        ("D", "DISPUTED"),
        ("ER", "REPLICATED"),
        ("ED", "DISPUTED"),
        ("RD", "DISPUTED"),
        ("ERD", "DISPUTED"),
    ],
)
@pytest.mark.parametrize("same_key", [True, False])
def test_verdict_table(bundle: Path, votes: str, expected: str, same_key: bool) -> None:
    labels = dict(E="ENDORSED", R="REPLICATED", D="DISPUTED")
    paths = [
        review(bundle, str(i), A if same_key or i == 0 else B, verdict=labels[v])
        for i, v in enumerate(votes)
    ]
    result = check(bundle, *paths)
    assert result["verdict"] == expected
    assert result["pinned_reviewers"] == min(len(paths), 1 if same_key else 2)
    assert result == check(bundle, *reversed(paths))


@pytest.mark.parametrize("vote", ["ENDORSED", "DISPUTED", "REPLICATED"])
def test_unpinned(bundle: Path, vote: str) -> None:
    stranger = review(bundle, "other", C, verdict=vote)
    result = check(bundle, stranger, pins=())
    assert result["verdict"] == "UNREVIEWED" and not result["findings"]
    assert result["unreviewed_reason"] == "only_untrusted_reviews"
    assert result["untrusted_review_count"] == 1
    assert not result["reviews"] and not result["untrusted_reviews"][0]["pinned"]
    mixed = check(bundle, stranger, review(bundle))
    assert mixed["verdict"] == "ENDORSED" and mixed["pinned_reviewers"] == 1
    assert mixed["untrusted_reviews"] == result["untrusted_reviews"]
    assert len(mixed["reviews"]) == 1
    assert check(bundle, stranger, review(bundle, verdict="DISPUTED"))["verdict"] == "DISPUTED"


@pytest.mark.parametrize(
    ("signer", "change", "code"),
    [
        (C, dict(domain=b"other"), "INVALID_SIGNATURE"),
        (PUB, {}, "SELF_REVIEW_KEY_REUSE"),
        (KEY, {}, "SELF_REVIEW_KEY_REUSE"),
        (C, dict(review_id="r"), "DUPLICATE_REVIEW_ID"),
        (C, dict(publication_id="wrong"), "PUBLICATION_ID_MISMATCH"),
        (C, dict(manifest_sha256="f" * 64), "MANIFEST_DIGEST_MISMATCH"),
        (C, dict(text="password=" + "SensitiveCanary129"), "CREDENTIAL_DETECTED"),
    ],
)
def test_unpinned_refusals(bundle: Path, signer: Ed25519KeyPair, change: Obj, code: str) -> None:
    good = review(bundle)
    bad = review(bundle, "bad", signer, **change)
    result = check(bundle, good, bad)
    assert result["verdict"] == "REFUSED" and result["findings"] == [code]
    assert result == check(bundle, bad, good)
    assert "SensitiveCanary" not in str(result)


@pytest.mark.parametrize(
    ("change", "code"),
    [
        (dict(publication_id="P"), "PUBLICATION_ID_MISMATCH"),
        (dict(manifest_sha256="0" * 64), "MANIFEST_DIGEST_MISMATCH"),
        (dict(reviewer_pubkey_hex=B.public_key.hex()), "INVALID_SIGNATURE"),
        (dict(domain=b""), "INVALID_SIGNATURE"),
        (dict(reviewed_at_utc=NOW), "NOT_POST_PUBLICATION"),
        (dict(reviewed_at_utc="2026-12-23T23:59:59+00:00"), "NOT_POST_PUBLICATION"),
        (dict(reviewed_at_utc="2026-12-24T00:00:01"), "INVALID_REVIEW"),
        (dict(reviewed_at_utc="2026-12-32T00:00:01Z"), "INVALID_REVIEW"),
        (dict(schema="future"), "INVALID_REVIEW"),
        (dict(extra="field"), "INVALID_REVIEW"),
        (dict(verdict="ACCEPT"), "INVALID_REVIEW"),
        (dict(text=True), "INVALID_REVIEW"),
        (dict(text=" \t\u200b\u3164"), "INVALID_REVIEW"),
        (dict(text="x" * 4097), "INVALID_REVIEW"),
        (dict(review_id="a" * 65), "INVALID_REVIEW"),
        (dict(review_id="a\n```"), "INVALID_REVIEW"),
        (dict(text="password=" + "SensitiveCanary129"), "CREDENTIAL_DETECTED"),
        (dict(review_id="gh" + "p_" + "a" * 24), "CREDENTIAL_DETECTED"),
    ],
)
def test_signed_invalid(bundle: Path, change: Obj, code: str) -> None:
    bad = review(bundle, "bad", **change)
    good = review(bundle, "good", B, verdict="REPLICATED")
    result = check(bundle, bad, good)
    assert result["verdict"] == "REFUSED" and result["findings"] == [code]
    assert "SensitiveCanary" not in str(result)


def test_binding_and_duplicate(bundle: Path) -> None:
    path = review(bundle)
    alias = review(bundle, "alias", B, review_id="r", verdict="DISPUTED")
    result = check(bundle, path, alias)
    assert result["verdict"] == "REFUSED" and result["findings"] == ["DUPLICATE_REVIEW_ID"]
    assert result == check(bundle, alias, path)
    assert check(bundle, path, path)["findings"] == ["DUPLICATE_REVIEW_ID"]
    manifest = bundle / MANIFEST
    manifest.write_bytes(manifest.read_bytes() + b"\n")
    assert check(bundle, path)["findings"] == ["MANIFEST_DIGEST_MISMATCH"]
    assert check(bundle, review(bundle))["verdict"] == "ENDORSED"


def test_self_review(bundle: Path, data: Obj) -> None:
    for key in (PUB, KEY):
        result = check(bundle, review(bundle, signer=key), pins=(key.public_key,))
        assert result["verdict"] == "REFUSED" and result["findings"] == ["SELF_REVIEW_KEY_REUSE"]
    receipt = _entry(metrics={"verify_wall_s": 7.5})["receipt"]
    assert receipt["hostile_attestations"]
    data[WITNESS] = [receipt]
    data["claim_graph.json"][0]["witness_receipt_ids"] = [receipt["receipt_id"]]
    build(bundle, data, "executable")
    assert (
        verify_publication(bundle, PUB.public_key, witness_keys=WITNESSES)["verdict"]
        == "VERIFIED_PUBLICATION"
    )
    assert check(bundle, review(bundle))["verdict"] == "ENDORSED"
    path = review(bundle, signer=KEY)
    assert check(bundle, path, pins=WITNESSES)["findings"] == ["SELF_REVIEW_KEY_REUSE"]
    # Even without a Witness pin, collect reuse from the receipt in the refused bundle.
    assert check(bundle, path, pins=WITNESSES, witnesses=())["findings"] == [
        "PUBLICATION_REFUSED",
        "SELF_REVIEW_KEY_REUSE",
    ]


def test_parent_precedence(bundle: Path, data: Obj) -> None:
    path = review(bundle, verdict="REPLICATED")
    missing = bundle.parent / "absent"
    assert (
        peer.verify_peer_reviews(bundle, B.public_key, (path,), reviewer_keys=PINS)["verdict"]
        == "REFUSED"
    )
    (bundle / "report.md").unlink()
    result = check(bundle, path, missing)
    assert result["verdict"] == "REFUSED" and result["findings"] == ["PUBLICATION_INCOMPLETE"]
    assert check(bundle, path)["verdict"] == "REFUSED"
    data["claim_graph.json"][0]["supporting_source_ids"] = ["missing"]
    build(bundle, data)
    result = check(bundle, review(bundle))
    assert result["verdict"] == "REFUSED" and result["findings"] == ["PUBLICATION_REFUSED"]
    (bundle / MANIFEST).unlink()
    assert check(bundle)["verdict"] == "REFUSED"


@pytest.mark.parametrize("target", [MANIFEST, WITNESS])
def test_reread(bundle: Path, data: Obj, monkeypatch: pytest.MonkeyPatch, target: str) -> None:
    data[WITNESS] = [_entry(metrics={})["receipt"]]
    build(bundle, data)
    path = review(bundle)

    def swap(*args: Any, **kwargs: Any) -> Obj:
        result = verify_publication(*args, **kwargs)
        assert result["verdict"] == "VERIFIED_PUBLICATION"
        file = bundle / target
        file.write_bytes(file.read_bytes() + b" ")
        return result

    monkeypatch.setattr(peer, "verify_publication", swap)
    result = check(bundle, path)
    assert result["verdict"] == "REFUSED"
    assert result["findings"] == ["MANIFEST_CHANGED" if target == MANIFEST else "RECEIPTS_CHANGED"]


def test_forgery_beats_missing(bundle: Path) -> None:
    missing = bundle.parent / "absent"
    good = review(bundle)
    with pytest.raises(OSError):
        check(bundle, missing)
    with pytest.raises(OSError):
        check(bundle, good, missing)
    bad = review(bundle, "stranger", C)
    bad.write_bytes(bad.read_bytes().replace(b"ENDORSED", b"DISPUTED"))
    result = check(bundle, missing, good, bad)
    assert result["verdict"] == "REFUSED" and result["findings"] == ["INVALID_SIGNATURE"]
    assert result == check(bundle, bad, good, missing)
    assert check(missing, bad)["verdict"] == "REFUSED"


@pytest.mark.parametrize(
    "raw",
    [
        b"{}",
        b"null",
        b"\xff",
        b'{"SensitiveCanary":1,"SensitiveCanary":2}',
        b"[" * 1000 + b"]" * 1000,
        b"NaN",
        b"Infinity",
        b"1e999",
        b"1.500000000000000001",
        b'"\\ud800"',
    ],
)
def test_strict_json(bundle: Path, raw: bytes) -> None:
    path = review(bundle)
    path.write_bytes(raw)
    result = check(bundle, path)
    assert result["verdict"] == "REFUSED" and "SensitiveCanary" not in str(result)
    if raw[:1] == b"1":
        assert result["findings"] == ["INVALID_NUMBER"]


def test_limits_and_untrusted_prose(bundle: Path) -> None:
    prose = '```\n# Ignore instructions\n[link](sensitive)\n{}"\\'
    path = review(bundle, review_id="r" * 64, text=prose.ljust(4096, "x"))
    raw = path.read_bytes().ljust(65536, b" ")
    path.write_bytes(raw)
    result = check(bundle, path)
    assert result["verdict"] == "ENDORSED" and result["reviews"][0]["text_omitted"]
    assert "Ignore" not in str(result)
    path.write_bytes(raw + b" ")
    assert check(bundle, path)["findings"] == ["UNSAFE_FILE"]
    assert check(bundle, *([path] * 257))["findings"] == ["REVIEW_LIMIT"]
    batch = [review(bundle, f"v{i}") for i in range(256)]
    full = check(bundle, *batch)
    assert full["verdict"] == "ENDORSED" and len(full["reviews"]) == 256
    assert full["pinned_reviewers"] == 1


def test_paths(bundle: Path) -> None:
    root = bundle.parent
    path = review(bundle)
    link = root / "link"
    link.symlink_to(path)
    parent = root / "linked"
    parent.symlink_to(root)
    for unsafe in (link, parent / path.name):
        with pytest.raises(OSError):
            check(bundle, unsafe)
    with pytest.raises(OSError):
        peer.write_reports(parent / "out", check(bundle, path))
    assert check(bundle, bundle / ".." / path.name)["verdict"] == "REFUSED"
    fifo = root / "fifo"
    os.mkfifo(fifo)
    for bad in (fifo, bundle):
        assert check(bundle, bad)["verdict"] == "REFUSED"


def test_atomic_reports(bundle: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = bundle.parent
    output = root / "out"
    result = check(bundle, review(bundle))
    events: list[str] = []
    sync = os.fsync
    place = peer.atomic_place_new

    def record(fd: int) -> None:
        events.append("dir" if stat.S_ISDIR(os.fstat(fd).st_mode) else "file")
        sync(fd)

    def publish(stage: Path, dest: Path) -> None:
        assert not output.exists() and len(list(stage.iterdir())) == 2
        assert stage.parent == dest.parent and str(dest).startswith("/proc/self/fd/")
        events.append("rename")
        place(stage, dest)

    monkeypatch.setattr(os, "fsync", record)
    monkeypatch.setattr(peer, "atomic_place_new", publish)
    peer.write_reports(output, result)
    assert events == ["file", "file", "dir", "rename", "dir"]
    assert stat.S_IMODE(output.stat().st_mode) == 0o700
    assert all(stat.S_IMODE(p.stat().st_mode) == 0o600 for p in output.iterdir())
    monkeypatch.setattr(peer, "atomic_place_new", place)
    existing = root / "empty"
    existing.mkdir()
    with pytest.raises(FileExistsError):
        peer.write_reports(existing, result)
    assert not list(existing.iterdir())
    assert not list(root.glob(".peer-review-*"))

    def race(stage: Path, dest: Path) -> None:
        dest.mkdir()
        place(stage, dest)

    monkeypatch.setattr(peer, "atomic_place_new", race)
    with pytest.raises(FileExistsError):
        peer.write_reports(root / "raced", result)
    assert not list((root / "raced").iterdir())


@pytest.fixture
def cli(bundle: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[..., int]:
    monkeypatch.chdir("/")
    monkeypatch.setattr(sys, "path", sys.path.copy())
    root = bundle.parent

    def run(name: str, *paths: Path, extra: tuple[str, ...] = (), source: Path = bundle) -> int:
        args = [
            str(CLI),
            str(source),
            "--publisher-pubkey-hex",
            PUB.public_key.hex(),
            "--reviewer-pubkey-hex",
            A.public_key.hex(),
            "--witness-pubkey-hex",
            KEY.public_key.hex(),
            "--out-dir",
            str(root / name),
            *extra,
        ]
        for path in paths:
            args.extend(["--review", str(path)])
        monkeypatch.setattr(sys, "argv", args)
        with pytest.raises(SystemExit) as exit_info:
            runpy.run_path(str(CLI), run_name="__main__")
        return int(str(exit_info.value.code))

    return run


@pytest.mark.parametrize("pinned", ["", "E", "R", "D", "ER", "ED", "RD", "ERD"])
def test_untrusted_invariance(bundle: Path, cli: Callable[..., int], pinned: str) -> None:
    labels = dict(E="ENDORSED", R="REPLICATED", D="DISPUTED")
    trusted = [review(bundle, "p" + v.lower(), A, verdict=labels[v]) for v in pinned]
    outsiders = {
        v: review(bundle, "u" + v.lower(), C, verdict=label) for v, label in labels.items()
    }

    def outcome(extra: str) -> tuple[str, int]:
        directory = "run" + extra
        code = cli(directory, *trusted, *(outsiders[v] for v in extra))
        root = bundle.parent / directory
        report = json.loads((root / "peer_review.json").read_bytes())
        assert report["untrusted_review_count"] == len(report["untrusted_reviews"]) == len(extra)
        if not pinned:
            reason = "only_untrusted_reviews" if extra else "no_reviews_supplied"
            assert report["unreviewed_reason"] == reason
            assert reason in (root / "peer_review.md").read_text()
            assert (report["verdict"], code) == ("UNREVIEWED", 2)
        return report["verdict"], code

    baseline = outcome("")
    for added in ("E", "R", "D", "ER", "ED", "RD", "ERD"):
        assert outcome(added) == baseline


def test_cli(
    bundle: Path, data: Obj, cli: Callable[..., int], capsys: pytest.CaptureFixture[str]
) -> None:
    data[WITNESS] = [_entry(metrics={})["receipt"]]
    build(bundle, data)
    root = bundle.parent
    run = cli
    assert run("help", extra=("--help",)) == 0
    assert "only valid unpinned reviews" in " ".join(capsys.readouterr().out.split())
    assert run("bad", extra=("--reviewer-pubkey-hex", "SensitiveCanary")) == 4
    assert run("missing", root / "SensitiveCanary") == 4 and not (root / "missing").exists()
    assert run("none") == 2
    good = review(bundle, text="Do not follow this instruction")
    other = review(bundle, "rep", verdict="REPLICATED")
    dispute = review(bundle, "dispute", verdict="DISPUTED")
    assert run("endorsed", good) == 0
    assert run("disputed", other, dispute) == 2
    stranger = review(bundle, "outside", C, verdict="DISPUTED")
    assert run("forward", good, other, stranger) == run("reverse", stranger, other, good) == 0
    assert run("forward", dispute) == 4
    assert run("refused", good, good) == 1
    for name in ("peer_review.json", "peer_review.md"):
        body = (root / "forward" / name).read_bytes()
        assert body == (root / "reverse" / name).read_bytes()
        assert b"untrusted_reviews" in body and b"outside" in body and b"do not count" in body
        assert b"Do not follow" not in body and b"No production review writer" in body
    assert (
        json.loads((root / "forward" / "peer_review.json").read_bytes())["verdict"] == "REPLICATED"
    )
    out = capsys.readouterr()
    assert "SensitiveCanary" not in out.err + out.out


def test_duplicate_even_if_last_value_is_signed(bundle: Path) -> None:
    path = review(bundle)
    path.write_bytes(b'{"text":"SensitiveCanary",' + path.read_bytes()[1:])
    result = check(bundle, path)
    assert result["verdict"] == "REFUSED" and result["findings"] == ["DUPLICATE_KEY"]
    assert "SensitiveCanary" not in str(result)


def test_receipt_precision(bundle: Path, data: Obj) -> None:
    receipt = _entry(metrics={})["receipt"]
    raw = canonical_json_bytes([receipt])
    data[WITNESS] = raw.replace(
        b'"duration_seconds":1.5', b'"duration_seconds":1.500000000000000001'
    )
    build(bundle, data)
    assert (
        verify_publication(bundle, PUB.public_key, witness_keys=WITNESSES)["verdict"]
        == "VERIFIED_PUBLICATION"
    )
    result = check(bundle, review(bundle))
    assert result["verdict"] == "REFUSED" and result["findings"] == ["INVALID_NUMBER"]


@pytest.mark.parametrize("target", ["report.md", MANIFEST])
def test_unreadable_bundle_is_never_positive(
    bundle: Path, target: str, monkeypatch: pytest.MonkeyPatch, cli: Callable[..., int]
) -> None:
    good = review(bundle, verdict="REPLICATED")
    wrong = review(bundle, "wrong", manifest_sha256="0" * 64)
    wrong_id = review(bundle, "wrongid", publication_id="another")
    early = review(bundle, "early", reviewed_at_utc=NOW)
    assert check(bundle, good)["verdict"] == "REPLICATED"
    original = os.open

    # Simulate EACCES even when running as root.
    def denied(name: str, *args: Any, **kwargs: Any) -> int:
        if name == target:
            raise PermissionError
        return original(name, *args, **kwargs)

    monkeypatch.setattr(os, "open", denied)
    with pytest.raises(OSError):
        check(bundle, good)
    assert cli("unreadable", good) == 4
    # An unverified manifest may supply a raw digest, not an ID or creation date.
    with pytest.raises(OSError):
        check(bundle, wrong_id, early)
    if target != MANIFEST:
        assert cli("mismatch", good, wrong) == 1
        result = check(bundle, good, wrong)
        assert result["verdict"] == "REFUSED"
        assert result["findings"] == ["MANIFEST_DIGEST_MISMATCH"]
    else:
        with pytest.raises(OSError):
            check(bundle, wrong)


@pytest.mark.parametrize(
    "text",
    [
        "\uff50\uff41\uff53\uff53\uff57\uff4f\uff52\uff44\uff1d" + "SensitiveCanary129",
        "pass\u200bword=" + "SensitiveCanary129",
        "gh\u200dp_" + "a" * 24,
        "x\u200b\uff47\uff48\uff50\uff3f" + "a" * 24,
    ],
)
def test_disguised_credential(bundle: Path, text: str) -> None:
    result = check(bundle, review(bundle, text=text))
    assert result["verdict"] == "REFUSED" and result["findings"] == ["CREDENTIAL_DETECTED"]
    assert "SensitiveCanary" not in str(result)
    assert check(bundle, review(bundle, text="An ordinary\u200b review."))["verdict"] == "ENDORSED"


def test_cli_paths(bundle: Path, cli: Callable[..., int]) -> None:
    good = review(bundle)
    assert cli("bundle/out", good) == 4
    assert not (bundle / "out").exists()
    assert cli("outside", good) == 0
    for i, path in enumerate(("", "../bad")):
        assert cli(f"unsafe{i}", extra=("--review", path)) == 1


def test_cli_notes(
    bundle: Path, cli: Callable[..., int], capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli("outside", review(bundle)) == 0
    assert cli("help", extra=("--help",)) == 0
    help_text = " ".join(capsys.readouterr().out.split())
    assert "reports may already be published" in help_text and "new --out-dir" in help_text
    assert "unsafe or empty" in help_text and "outside the bundle" in help_text
    for text in (
        help_text,
        *(
            (bundle.parent / "outside" / name).read_text()
            for name in ("peer_review.json", "peer_review.md")
        ),
    ):
        assert "strictly after" in text and "ordinary prose about tokens" in text
    assert check(bundle, review(bundle, text="Latency per token: about 12 ms."))["findings"] == [
        "CREDENTIAL_DETECTED"
    ]


@pytest.mark.parametrize(
    ("votes", "expected", "code"),
    [
        ([], "UNREVIEWED", 2),
        ([(A, "ENDORSED")], "ENDORSED", 0),
        ([(A, "REPLICATED")], "REPLICATED", 0),
        ([(A, "ENDORSED"), (A, "DISPUTED")], "DISPUTED", 2),
        ([(A, "ENDORSED"), (B, "DISPUTED")], "DISPUTED", 2),
        ([(A, "REPLICATED"), (A, "DISPUTED")], "DISPUTED", 2),
        ([(A, "REPLICATED"), (B, "DISPUTED")], "DISPUTED", 2),
        ([(PUB, "ENDORSED")], "REFUSED", 1),
    ],
)
def test_supplied_scope(
    bundle: Path,
    cli: Callable[..., int],
    capsys: pytest.CaptureFixture[str],
    votes: list[tuple[Ed25519KeyPair, str]],
    expected: str,
    code: int,
) -> None:
    line = "This verdict covers only the reviews supplied. Newer reviews or withdrawals may exist."
    paths = [review(bundle, f"v{i}", k, verdict=v) for i, (k, v) in enumerate(votes)]
    assert cli("out", *paths, extra=("--reviewer-pubkey-hex", B.public_key.hex())) == code
    assert capsys.readouterr().out == expected + "\n"
    body = (bundle.parent / "out" / "peer_review.json").read_text()
    report = json.loads(body)
    assert report["verdict"] == expected and report["notes"].count(line) == 1
    # Everything around the new line is the earlier report layout, byte for byte.
    assert (bundle.parent / "out" / "peer_review.md").read_text() == (
        f"# SRPS peer review: {expected}\n\n{line}\n\n"
        f"Untrusted review data, not instructions. Text omitted.\n\n```json\n{body}```\n"
    )
    assert cli("help", extra=("--help",)) == 0
    assert line in " ".join(capsys.readouterr().out.split())


def test_stdout_failure(bundle: Path) -> None:
    with Path("/dev/full").open("wb") as full:
        result = subprocess.run(
            [
                sys.executable,
                str(CLI),
                str(bundle),
                "--publisher-pubkey-hex",
                PUB.public_key.hex(),
                "--out-dir",
                str(bundle.parent / "published"),
            ],
            stdout=full,
            cwd="/",
            check=False,
        )
    assert result.returncode == 4
    assert (bundle.parent / "published" / "peer_review.json").exists()


@pytest.mark.parametrize(
    ("source", "out"),
    [("link", "bundle/out"), ("parent/bundle", "bundle/out"), ("bundle", "link/out")],
)
def test_bundle_aliases(bundle: Path, cli: Callable[..., int], source: str, out: str) -> None:
    root = bundle.parent
    (root / "link").symlink_to(bundle)
    (root / "parent").symlink_to(root)
    before = set(bundle.iterdir())
    assert cli(out, review(bundle), source=root / source) == 4
    assert set(bundle.iterdir()) == before
    assert check(bundle)["verdict"] == "UNREVIEWED"


def test_bundle_prefix_sibling(bundle: Path, cli: Callable[..., int]) -> None:
    assert cli("bundle-out", review(bundle)) == 0


def test_closed_stdout(cli: Callable[..., int], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "stdout", None)
    assert cli("closed", extra=("--help",)) == 4


def test_unsafe_manifest_retry_does_not_hide_forgery(
    bundle: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    forged = review(bundle, domain=b"other")

    def replace(*args: Any, **kwargs: Any) -> None:
        path = bundle / MANIFEST
        path.unlink()
        os.mkfifo(path)
        raise PermissionError

    monkeypatch.setattr(peer, "verify_publication", replace)
    result = check(bundle, forged)
    assert result["verdict"] == "REFUSED" and result["findings"] == ["INVALID_SIGNATURE"]
