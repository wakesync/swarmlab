"""Offline tests for MC-10b: pinned public Witness receipts inside public exhibit bundles."""

from __future__ import annotations

import hashlib
import json
import os
import re
import traceback
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest

from swarmlab.contracts import ed25519
from swarmlab.contracts.mission_control import (
    ExhibitDocument,
    ExhibitSignatureCheck,
    ExhibitStage,
    canonical_mission_bytes,
)
from swarmlab.contracts.public_receipt import (
    MAX_PUBLIC_RECEIPT_BYTES,
    PinnedKeyring,
    PinnedPublicKey,
    PublicWitnessReceipt,
    canonical_public_receipt_bytes,
    sign_public_witness_receipt,
)
from swarmlab.dashboard import (
    DvrSource,
    PublicExhibitBundle,
    StaticExportError,
    export_public_exhibit,
    load_public_exhibit,
)
from swarmlab.dashboard.public_bundle import MANIFEST_FILE, seal
from swarmlab.dashboard.public_exhibit import (
    EXHIBIT_KIND,
    MAX_RECEIPTS,
    PINNED_CHECK,
    PUBLISHER_CHECK,
    UNVERIFIED,
    build_public_exhibit,
)
from swarmlab.telemetry import flusher
from test_public_mission_export import (
    BASE_SHA,
    PATCH_SHA,
    VERIFY_CMD,
    _flush_dvr,
    _sample_exhibit,
    _signed_witness_evidence,
)

# Public fixture seeds. Never use them in production.
SEED = b"\x21" * 32
OTHER_SEED = b"\x22" * 32
KEY_ID = "witness-01"


def _pin(seed: bytes = SEED, *, key_id: str = KEY_ID, status: str = "active") -> PinnedPublicKey:
    return PinnedPublicKey.model_validate(
        {
            "key_id": key_id,
            "public_key_hex": ed25519.public_key_from_seed(seed).hex(),
            "status": status,
        }
    )


RING = PinnedKeyring(keys=(_pin(), _pin(OTHER_SEED, key_id="witness-02")))


def _receipt(*, seed: bytes = SEED, **changes: object) -> PublicWitnessReceipt:
    """Sign a receipt that fits :func:`_exhibit`, after ``changes``. The signature is valid."""
    fields: dict[str, object] = {
        "key_id": KEY_ID,
        "node_alias": "node-04",
        "attempt_public_id": "60f7f2e0b526",
        "fact_id": "fact-fp2-node-04",
        "base_sha": BASE_SHA,
        "patch_sha256": PATCH_SHA,
        "verify_cmd_sha256": hashlib.sha256(VERIFY_CMD.encode()).hexdigest(),
        "outcome": "pass",
        "sealed_sandbox": True,
        "dvr_manifest_sha256": None,
        "issued_at": "2026-12-30T12:00:00Z",
        "request_nonce": "rerun-01",
        **changes,
    }
    return sign_public_witness_receipt(fields, seed=seed, key_id=str(fields["key_id"]))


def _exhibit(
    *nodes: str | None,
    check: ExhibitSignatureCheck = PINNED_CHECK,
    dvr_manifest_sha256: str | None = None,
) -> ExhibitDocument:
    """The sample exhibit with one rerun on node-04, or with one rerun on each of ``nodes``."""
    exhibit = _sample_exhibit(
        dvr_manifest_sha256=dvr_manifest_sha256,
        signature_check=check,
        with_seq=dvr_manifest_sha256 is not None,
    )
    if not nodes:
        return exhibit
    stages = tuple(ExhibitStage(kind="rerun", node=node) for node in nodes)
    return exhibit.model_copy(update={"stages": stages})


def _reseal(root: Path) -> None:
    """Write a manifest that matches whatever files the bundle holds now."""
    (root / MANIFEST_FILE).unlink(missing_ok=True)
    files = {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    (root / MANIFEST_FILE).write_bytes(seal(EXHIBIT_KIND, files)[MANIFEST_FILE])


def _write_bundle(root: Path, exhibit: ExhibitDocument, wires: Sequence[bytes]) -> Path:
    """Write a consistent bundle as an attacker can: right names and digests, no checks."""
    (root / "receipts").mkdir(parents=True)
    (root / "exhibit.json").write_bytes(canonical_mission_bytes(exhibit))
    for wire in wires:
        (root / "receipts" / f"{hashlib.sha256(wire).hexdigest()}.json").write_bytes(wire)
    _reseal(root)
    return root


def _refused_everywhere(
    tmp_path: Path,
    exhibit: ExhibitDocument,
    receipts: Sequence[PublicWitnessReceipt | bytes],
    match: str,
    keyring: PinnedKeyring | None = RING,
    **bindings: Any,
) -> None:
    """Require the same refusal on export, before any write, and on load of a sealed bundle."""
    out = tmp_path / "refused"
    with pytest.raises(StaticExportError, match=match):
        export_public_exhibit(exhibit, out, receipts=receipts, keyring=keyring, **bindings)
    assert not out.exists()
    wires = [r if isinstance(r, bytes) else canonical_public_receipt_bytes(r) for r in receipts]
    root = _write_bundle(tmp_path / "forged", exhibit, wires)
    with pytest.raises(StaticExportError, match=match):
        load_public_exhibit(root, flusher, keyring=keyring, **bindings)


@pytest.fixture
def signed(tmp_path: Path) -> tuple[Path, PublicExhibitBundle]:
    out = tmp_path / "signed"
    bundle = export_public_exhibit(_exhibit(), out, receipts=(_receipt(),), keyring=RING)
    return out, bundle


def _receipt_file(root: Path) -> Path:
    (path,) = (root / "receipts").iterdir()
    return path


# Unsigned bundles ----------------------------------------------------------


@pytest.mark.parametrize(
    ("check", "exhibit_sha256", "manifest_sha256"),
    [
        (
            UNVERIFIED,
            "0889990a85bae95a82905a879edc83e0c966dacf3f8e41dd8a522a23f7a76da6",
            "66b207c44d8b05eb6b6502d27a2ba96ea69c03854f5858ad59ea3741a9ae81b0",
        ),
        (
            PUBLISHER_CHECK,
            "988c723e65a413712d86c01901c0a176b061e61e30ff2c5f9df3f3fc4a8754fd",
            "98f97268cf4cc77ea967ff60f42a7652edb4c7ae36d17e79870bc2446b536d0e",
        ),
    ],
)
def test_unsigned_bundle_is_the_same_as_before_receipts_existed(
    tmp_path: Path, check: ExhibitSignatureCheck, exhibit_sha256: str, manifest_sha256: str
) -> None:
    """The digests were recorded with the code of commit 6acf32e1, which had no receipts."""
    out = tmp_path / "out"
    evidence = (_signed_witness_evidence(),) if check == PUBLISHER_CHECK else ()
    bundle = export_public_exhibit(_exhibit(check=check), out, evidence=evidence)
    digests = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir()}
    assert digests == {"exhibit.json": exhibit_sha256, "manifest.json": manifest_sha256}
    # A keyring alone changes nothing: this bundle claims no pinned signature.
    assert load_public_exhibit(out, flusher) == bundle
    assert load_public_exhibit(out, flusher, keyring=RING) == bundle


def test_unsigned_replay_bundle_holds_only_the_known_files(tmp_path: Path) -> None:
    run_id, digest, vocabulary = _flush_dvr(tmp_path / "dvr")
    exhibit = _exhibit(check=UNVERIFIED, dvr_manifest_sha256=digest)
    bundle = export_public_exhibit(
        exhibit,
        tmp_path / "out",
        dvr=DvrSource(flusher, tmp_path / "dvr", run_id),
        vocabulary=vocabulary,
    )
    source = [p for p in (tmp_path / "dvr" / "runs").rglob("*") if p.is_file()]
    files = {
        "exhibit.json": canonical_mission_bytes(exhibit),
        "vocabulary.json": canonical_mission_bytes(vocabulary),
        **{f"dvr/{p.relative_to(tmp_path / 'dvr')}": p.read_bytes() for p in source},
    }
    assert bundle.files == seal(EXHIBIT_KIND, files)
    assert load_public_exhibit(tmp_path / "out", flusher) == bundle


# Signed bundles ------------------------------------------------------------


def test_signed_round_trip(signed: tuple[Path, PublicExhibitBundle]) -> None:
    out, bundle = signed
    raw = canonical_public_receipt_bytes(_receipt())
    name = f"receipts/{hashlib.sha256(raw).hexdigest()}.json"
    assert set(bundle.files) == {"exhibit.json", name, MANIFEST_FILE}
    assert bundle.files[name] == (out / name).read_bytes() == raw
    assert bundle.exhibit.signature_check == PINNED_CHECK
    for require_signed in (False, True):
        loaded = load_public_exhibit(out, flusher, keyring=RING, require_signed=require_signed)
        assert loaded == bundle
    # Canonical bytes are accepted in place of the object and give the same bundle.
    assert build_public_exhibit(_exhibit(), receipts=(raw,), keyring=RING) == bundle
    # The pin is configuration of the reader. The bundle must not offer one.
    pin = RING.keys[0].public_key_hex.encode()
    assert not any(pin in data for data in bundle.files.values())


def test_signed_replay_binds_the_dvr_manifest(tmp_path: Path) -> None:
    run_id, digest, vocabulary = _flush_dvr(tmp_path / "dvr")
    exhibit = _exhibit(dvr_manifest_sha256=digest)
    source = DvrSource(flusher, tmp_path / "dvr", run_id)

    def build(receipt: PublicWitnessReceipt, out: Path) -> PublicExhibitBundle:
        return export_public_exhibit(
            exhibit, out, dvr=source, vocabulary=vocabulary, receipts=(receipt,), keyring=RING
        )

    bundle = build(_receipt(dvr_manifest_sha256=digest), tmp_path / "out")
    assert load_public_exhibit(tmp_path / "out", flusher, keyring=RING) == bundle
    for other in (None, "0" * 64):
        with pytest.raises(StaticExportError, match="another patch, attempt or replay"):
            build(_receipt(dvr_manifest_sha256=other), tmp_path / "bad")
        assert not (tmp_path / "bad").exists()


def test_envelopes_beside_receipts_are_checked_and_never_copied() -> None:
    envelope = _signed_witness_evidence()
    bundle = build_public_exhibit(
        _exhibit(), evidence=(envelope,), receipts=(_receipt(),), keyring=RING
    )
    published = b"".join(bundle.files.values())
    for private in ("robot-swarm-3", "daemon-private", "nonce-0001", "verify-run-0001"):
        assert private.encode() not in published
    refused = [
        ("did not pass", _signed_witness_evidence(exit_code=1), _receipt()),
        ("another source or command", envelope, _receipt(base_sha="2" * 40)),
        ("another source or command", envelope, _receipt(verify_cmd_sha256="2" * 64)),
    ]
    for match, evidence, receipt in refused:
        with pytest.raises(StaticExportError, match=match):
            build_public_exhibit(
                _exhibit(), evidence=(evidence,), receipts=(receipt,), keyring=RING
            )


# Claim, keyring and require_signed -----------------------------------------


@pytest.mark.parametrize("check", [UNVERIFIED, PUBLISHER_CHECK, PINNED_CHECK])
def test_require_signed_refuses_a_missing_receipt(
    tmp_path: Path, check: ExhibitSignatureCheck
) -> None:
    evidence = () if check == UNVERIFIED else (_signed_witness_evidence(),)
    out = tmp_path / "out"
    with pytest.raises(StaticExportError, match="signed exhibit is required"):
        export_public_exhibit(
            _exhibit(check=check), out, evidence=evidence, keyring=RING, require_signed=True
        )
    assert not out.exists()
    root = tmp_path / "root"
    root.mkdir()
    (root / "exhibit.json").write_bytes(canonical_mission_bytes(_exhibit(check=check)))
    _reseal(root)
    for keyring in (RING, None):
        with pytest.raises(StaticExportError, match="signed exhibit is required"):
            load_public_exhibit(root, flusher, keyring=keyring, require_signed=True)
    if check == PINNED_CHECK:
        # Without require_signed, the claim alone is still refused.
        with pytest.raises(StaticExportError, match="stronger signature check"):
            build_public_exhibit(_exhibit(), evidence=evidence, keyring=RING)
        with pytest.raises(StaticExportError, match="stronger signature check"):
            load_public_exhibit(root, flusher, keyring=RING)


def test_receipt_without_a_keyring_is_refused(tmp_path: Path) -> None:
    _refused_everywhere(tmp_path, _exhibit(), (_receipt(),), "needs a pinned keyring", None)


@pytest.mark.parametrize("checked_by", ["publisher", "browser", "unverified"])
@pytest.mark.parametrize("pinned", [False, True])
@pytest.mark.parametrize("browser", [False, True])
def test_receipts_need_exactly_the_pinned_claim(
    tmp_path: Path, checked_by: str, pinned: bool, browser: bool
) -> None:
    check = ExhibitSignatureCheck.model_validate(
        {"checked_by": checked_by, "key_pinned": pinned, "browser_verifiable": browser}
    )
    if check == PINNED_CHECK:
        assert build_public_exhibit(_exhibit(), receipts=(_receipt(),), keyring=RING)
        return
    _refused_everywhere(tmp_path, _exhibit(check=check), (_receipt(),), "does not claim")
    if check not in (UNVERIFIED, PUBLISHER_CHECK):
        with pytest.raises(StaticExportError, match="stronger signature check"):
            build_public_exhibit(_exhibit(check=check), evidence=(_signed_witness_evidence(),))


# Keys and signatures -------------------------------------------------------


@pytest.mark.parametrize(
    ("pins", "match"),
    [
        ((_pin(key_id="witness-02"),), "unknown or revoked pin"),
        ((_pin(status="revoked"),), "unknown or revoked pin"),
        ((_pin(OTHER_SEED),), "invalid receipt signature"),
        # Another active pin must not stand in for the revoked one.
        ((_pin(status="revoked"), _pin(OTHER_SEED, key_id="witness-02")), "unknown or revoked"),
    ],
    ids=["unknown", "revoked", "other-key", "revoked-beside-active"],
)
def test_untrusted_keys_are_refused(
    tmp_path: Path, pins: tuple[PinnedPublicKey, ...], match: str
) -> None:
    _refused_everywhere(tmp_path, _exhibit(), (_receipt(),), match, PinnedKeyring(keys=pins))


def test_bad_signature_is_refused(tmp_path: Path) -> None:
    good = _receipt()
    digit = "0" if good.signature_hex[0] != "0" else "1"
    bad = good.model_copy(update={"signature_hex": digit + good.signature_hex[1:]})
    _refused_everywhere(tmp_path, _exhibit(), (bad,), "invalid receipt signature")


def test_one_bad_receipt_among_good_ones_is_refused(tmp_path: Path) -> None:
    forged = _receipt(seed=OTHER_SEED, node_alias="node-05", request_nonce="rerun-02")
    exhibit = _exhibit("node-04", "node-05")
    _refused_everywhere(tmp_path, exhibit, (_receipt(), forged), "invalid receipt signature")


# Binding to the exhibit ----------------------------------------------------


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"patch_sha256": "b" * 64}, "another patch, attempt or replay"),
        ({"attempt_public_id": "60f7f2e0b527"}, "another patch, attempt or replay"),
        ({"dvr_manifest_sha256": "d" * 64}, "another patch, attempt or replay"),
        ({"outcome": "fail"}, "receipt policy not satisfied"),
        ({"outcome": "fail", "sealed_sandbox": False}, "receipt policy not satisfied"),
        ({"node_alias": "node-03"}, "receipt of its own from its node"),
    ],
    ids=["patch", "attempt", "replay", "failed", "failed-unsealed", "node"],
)
def test_valid_receipt_for_something_else_is_refused(
    tmp_path: Path, changes: dict[str, Any], match: str
) -> None:
    _refused_everywhere(tmp_path, _exhibit(), (_receipt(**changes),), match)


def test_each_rerun_needs_a_receipt_from_its_node(tmp_path: Path) -> None:
    four = _receipt()
    five = _receipt(
        seed=OTHER_SEED, key_id="witness-02", node_alias="node-05", request_nonce="rerun-02"
    )
    four_again = _receipt(request_nonce="rerun-03")
    accepted: list[tuple[tuple[str | None, ...], tuple[PublicWitnessReceipt, ...]]] = [
        (("node-04", "node-05"), (five, four)),
        (("node-04", "node-04"), (four, four_again)),
        (("node-05", None), (four, five)),
        ((None,), (four,)),
    ]
    for nodes, receipts in accepted:
        assert build_public_exhibit(_exhibit(*nodes), receipts=receipts, keyring=RING)
    refused: list[tuple[tuple[str | None, ...], tuple[PublicWitnessReceipt, ...]]] = [
        (("node-04", "node-05"), (four,)),
        (("node-04", "node-05"), (four, four_again)),
        (("node-04", "node-04"), (four, five)),
        (("node-04", None), (four,)),
        (("node-06", None), (four, five)),
    ]
    for index, (nodes, receipts) in enumerate(refused):
        folder = tmp_path / str(index)
        _refused_everywhere(folder, _exhibit(*nodes), receipts, "receipt of its own from its node")


def test_exhibit_without_a_rerun_stage_still_needs_one_receipt() -> None:
    exhibit = _exhibit().model_copy(update={"stages": (ExhibitStage(kind="receipt"),)})
    assert build_public_exhibit(exhibit, receipts=(_receipt(),), keyring=RING)
    with pytest.raises(StaticExportError, match="stronger signature check"):
        build_public_exhibit(exhibit, keyring=RING)


def test_duplicates_and_shared_nonces_do_not_count_twice(tmp_path: Path) -> None:
    exhibit = _exhibit("node-04", "node-04")
    match = "share one request nonce"
    with pytest.raises(StaticExportError, match=match):
        build_public_exhibit(exhibit, receipts=(_receipt(), _receipt()), keyring=RING)
    _refused_everywhere(tmp_path, exhibit, (_receipt(), _receipt(fact_id="other")), match)


@pytest.mark.parametrize(
    "changes", [{"fact_id": "other"}, {"base_sha": "2" * 40}, {"verify_cmd_sha256": "2" * 64}]
)
def test_receipts_must_share_one_source_and_command(
    tmp_path: Path, changes: dict[str, Any]
) -> None:
    second = _receipt(
        seed=OTHER_SEED,
        key_id="witness-02",
        node_alias="node-05",
        request_nonce="rerun-02",
        **changes,
    )
    exhibit = _exhibit("node-04", "node-05")
    _refused_everywhere(tmp_path, exhibit, (_receipt(), second), "share one source and command")


def test_number_of_receipts_is_limited(tmp_path: Path) -> None:
    wires = [b"%d" % index for index in range(MAX_RECEIPTS + 1)]
    _refused_everywhere(tmp_path, _exhibit(), wires, "too many public receipts")
    # The limit applies before any file is read: these files are too large to be read at all.
    root = _write_bundle(tmp_path / "large", _exhibit(), ())
    for index in range(MAX_RECEIPTS + 1):
        (root / "receipts" / f"{index}.json").write_bytes(b" " * (MAX_PUBLIC_RECEIPT_BYTES + 1))
    with pytest.raises(StaticExportError, match="too many public receipts"):
        load_public_exhibit(root, flusher, keyring=RING)


# Tampering with files ------------------------------------------------------


def _regions(raw: bytes) -> set[int]:
    """First, middle and last byte of every key, value and separator of a flat JSON object."""
    spans = [m.span() for m in re.finditer(rb'"[^"]*"|[a-z]+|[{}:,]+', raw)]
    assert sum(end - start for start, end in spans) == len(raw)
    return {i for start, end in spans for i in (start, (start + end) // 2, end - 1)}


def test_altered_byte_in_any_region_is_refused(signed: tuple[Path, PublicExhibitBundle]) -> None:
    out, bundle = signed
    path = _receipt_file(out)
    raw = path.read_bytes()
    manifest = bundle.files[MANIFEST_FILE]
    for index in sorted(_regions(raw)):
        changed = bytearray(raw)
        changed[index] ^= 0x01
        path.write_bytes(changed)
        with pytest.raises(StaticExportError):
            load_public_exhibit(out, flusher, keyring=RING)
        # The same change with a manifest and a file name that both match it.
        path.unlink()
        renamed = path.with_name(f"{hashlib.sha256(changed).hexdigest()}.json")
        renamed.write_bytes(changed)
        _reseal(out)
        with pytest.raises(StaticExportError, match="public receipt"):
            load_public_exhibit(out, flusher, keyring=RING)
        renamed.unlink()
        path.write_bytes(raw)
        (out / MANIFEST_FILE).write_bytes(manifest)
    assert load_public_exhibit(out, flusher, keyring=RING) == bundle


def test_altered_exhibit_or_manifest_is_refused(signed: tuple[Path, PublicExhibitBundle]) -> None:
    out, bundle = signed
    other = _exhibit().model_copy(update={"patch_sha256": "b" * 64})
    (out / "exhibit.json").write_bytes(canonical_mission_bytes(other))
    _reseal(out)
    with pytest.raises(StaticExportError, match="another patch"):
        load_public_exhibit(out, flusher, keyring=RING)
    (out / "exhibit.json").write_bytes(bundle.files["exhibit.json"])
    changed = bytearray(bundle.files[MANIFEST_FILE])
    changed[len(changed) // 2] ^= 0x01
    (out / MANIFEST_FILE).write_bytes(changed)
    with pytest.raises(StaticExportError, match="does not match the verified content"):
        load_public_exhibit(out, flusher, keyring=RING)


def test_removed_receipt_is_refused(signed: tuple[Path, PublicExhibitBundle]) -> None:
    out, _ = signed
    _receipt_file(out).unlink()
    _reseal(out)
    with pytest.raises(StaticExportError, match="stronger signature check"):
        load_public_exhibit(out, flusher, keyring=RING)
    # With the claim removed too, only require_signed tells a reader what is missing.
    (out / "receipts").rmdir()
    (out / "exhibit.json").write_bytes(canonical_mission_bytes(_exhibit(check=UNVERIFIED)))
    _reseal(out)
    assert load_public_exhibit(out, flusher, keyring=RING).exhibit.signature_check == UNVERIFIED
    with pytest.raises(StaticExportError, match="signed exhibit is required"):
        load_public_exhibit(out, flusher, keyring=RING, require_signed=True)


def _add_copy(path: Path) -> None:
    path.with_name("copy.json").write_bytes(path.read_bytes())


def _add_junk(path: Path) -> None:
    path.with_name("junk.json").write_bytes(b"{}")


def _add_unlisted_receipt(path: Path) -> None:
    raw = canonical_public_receipt_bytes(_receipt(request_nonce="rerun-02"))
    path.with_name(f"{hashlib.sha256(raw).hexdigest()}.json").write_bytes(raw)


def _add_folder(path: Path) -> None:
    path.with_name("folder").mkdir()


def _rename(path: Path) -> None:
    path.rename(path.with_name("0" * 64 + ".json"))


def _link_file(path: Path) -> None:
    target = path.parents[2] / "target.json"
    path.rename(target)
    os.symlink(target, path)


def _link_folder(path: Path) -> None:
    target = path.parents[2] / "target"
    path.parent.rename(target)
    os.symlink(target, path.parent)


def _oversize(path: Path) -> None:
    raw = path.read_bytes()
    path.write_bytes(raw + b" " * (MAX_PUBLIC_RECEIPT_BYTES + 1 - len(raw)))


def _fifo(path: Path) -> None:
    path.unlink()
    os.mkfifo(path)


@pytest.mark.parametrize(
    ("change", "match"),
    [
        (_add_copy, "share one request nonce"),
        (_add_junk, "does not verify"),
        (_add_unlisted_receipt, "does not match the verified content"),
        (_add_folder, "unreadable"),
        (_rename, "unexpected entry"),
        (_link_file, "unreadable"),
        (_link_folder, "unreadable"),
        (_oversize, "unreadable"),
        (_fifo, "unreadable"),
    ],
)
def test_changed_receipt_folder_is_refused(
    signed: tuple[Path, PublicExhibitBundle], change: Callable[[Path], None], match: str
) -> None:
    out, _ = signed
    change(_receipt_file(out))
    with pytest.raises(StaticExportError, match=match):
        load_public_exhibit(out, flusher, keyring=RING)


@pytest.mark.parametrize(
    ("target", "match"),
    [
        ("folder", "unexpected entry"),
        # A link is refused when it is opened, also when nothing would be found behind it.
        ("link", "unreadable"),
        ("dangling-link", "unreadable"),
        ("file", "unreadable"),
    ],
)
def test_unsigned_bundle_with_an_empty_receipt_entry_is_refused(
    tmp_path: Path, target: str, match: str
) -> None:
    out = tmp_path / "out"
    export_public_exhibit(_exhibit(check=UNVERIFIED), out)
    if target == "folder":
        (out / "receipts").mkdir()
    elif target == "file":
        (out / "receipts").write_bytes(b"")
    else:
        if target == "link":
            (tmp_path / "elsewhere").mkdir()
        os.symlink(tmp_path / "elsewhere", out / "receipts")
    with pytest.raises(StaticExportError, match=match):
        load_public_exhibit(out, flusher)


def test_receipt_that_is_not_canonical_is_refused(tmp_path: Path) -> None:
    raw = canonical_public_receipt_bytes(_receipt())
    fields: dict[str, Any] = json.loads(raw)
    wires = [
        raw + b"\n",
        json.dumps(fields, sort_keys=True).encode(),
        json.dumps(dict(reversed(fields.items())), separators=(",", ":")).encode(),
        raw.replace(b"node-04", b"node-\\u00304"),
    ]
    for index, wire in enumerate(wires):
        assert json.loads(wire) == fields
        _refused_everywhere(tmp_path / str(index), _exhibit(), (wire,), "not canonical JSON")
    with pytest.raises(StaticExportError, match="oversized receipt"):
        build_public_exhibit(
            _exhibit(), receipts=(raw + b" " * MAX_PUBLIC_RECEIPT_BYTES,), keyring=RING
        )


# Privacy of errors ---------------------------------------------------------

CANARY = "canary7f3a"
SECRET = "sk" + "-live-" + CANARY + "9876543210"


def _assert_silent(exc: BaseException) -> None:
    """The canary is in no text of the exception, nor in any exception that it still holds."""
    pending: list[BaseException | None] = [exc]
    while pending:
        current = pending.pop()
        if current is None:
            continue
        assert CANARY not in str(current) and CANARY not in repr(current)
        assert CANARY not in repr(vars(current))
        pending += [current.__cause__, current.__context__]
    assert CANARY not in "".join(traceback.format_exception(exc))
    assert exc.__cause__ is None and exc.__context__ is None


def _raw_with(name: str, value: str) -> bytes:
    fields: dict[str, Any] = json.loads(canonical_public_receipt_bytes(_receipt()))
    return json.dumps({**fields, name: value}, sort_keys=True, separators=(",", ":")).encode()


@pytest.mark.parametrize(
    "receipt",
    [
        _receipt(request_nonce=CANARY, patch_sha256="b" * 64),
        _receipt(request_nonce=CANARY, node_alias="node-09"),
        _receipt(fact_id=CANARY, outcome="fail"),
        _receipt(fact_id=CANARY, seed=OTHER_SEED),
        _receipt(key_id=CANARY),
        canonical_public_receipt_bytes(_receipt(fact_id=CANARY)) + b"\n",
        _raw_with("fact_id", SECRET),
        _raw_with(SECRET, "extra field"),
        _raw_with("patch_sha256", CANARY),
        b'{"' + CANARY.encode() + b'":',
        CANARY.encode() + b"\xff",
    ],
    ids=[
        "patch",
        "node",
        "failed",
        "signature",
        "key-id",
        "not-canonical",
        "private-value",
        "private-key",
        "bad-digest",
        "bad-json",
        "bad-utf8",
    ],
)
def test_refused_receipt_is_never_repeated(
    tmp_path: Path, receipt: PublicWitnessReceipt | bytes
) -> None:
    out = tmp_path / "out"
    with pytest.raises(StaticExportError) as exporting:
        export_public_exhibit(_exhibit(), out, receipts=(receipt,), keyring=RING)
    assert not out.exists()
    wire = receipt if isinstance(receipt, bytes) else canonical_public_receipt_bytes(receipt)
    root = _write_bundle(tmp_path / "root", _exhibit(), (wire,))
    with pytest.raises(StaticExportError) as loading:
        load_public_exhibit(root, flusher, keyring=RING)
    for caught in (exporting, loading):
        _assert_silent(caught.value)


def test_invalid_keyring_is_refused_without_its_details() -> None:
    pin = RING.keys[0].model_copy(update={"public_key_hex": CANARY})
    ring = RING.model_copy(update={"keys": (pin,)})
    with pytest.raises(StaticExportError) as caught:
        build_public_exhibit(_exhibit(), receipts=(_receipt(),), keyring=ring)
    assert str(caught.value) == "a public receipt does not verify: ValidationError"
    _assert_silent(caught.value)


def test_refused_exhibit_envelope_or_file_name_is_never_repeated(
    signed: tuple[Path, PublicExhibitBundle],
) -> None:
    out, bundle = signed
    evidence = _signed_witness_evidence(node=CANARY, daemon_id=CANARY)
    broken = _signed_witness_evidence()
    broken = type(broken)({**broken.envelope, "base_sha": [CANARY]}, broken.public_key_hex, CANARY)
    refused: list[tuple[ExhibitDocument, Any]] = [
        (_exhibit().model_copy(update={"title": SECRET}), ()),
        (_exhibit().model_copy(update={"patch_sha256": CANARY}), ()),
        (_exhibit().model_copy(update={"attempt_public_id": CANARY}), ()),
        (_exhibit("node-04", "node-04"), (evidence,)),
        (_exhibit(), (broken,)),
    ]
    for exhibit, envelopes in refused:
        with pytest.raises(StaticExportError) as building:
            build_public_exhibit(exhibit, evidence=envelopes, receipts=(_receipt(),), keyring=RING)
        _assert_silent(building.value)
    path = _receipt_file(out)
    path.rename(path.with_name(CANARY))
    with pytest.raises(StaticExportError) as renamed:
        load_public_exhibit(out, flusher, keyring=RING)
    _assert_silent(renamed.value)
    path.with_name(CANARY).rename(path)
    (out / "exhibit.json").write_bytes(b'{"' + CANARY.encode() + b'":')
    with pytest.raises(StaticExportError) as unreadable:
        load_public_exhibit(out, flusher, keyring=RING)
    _assert_silent(unreadable.value)
    (out / "exhibit.json").write_bytes(bundle.files["exhibit.json"])
    assert load_public_exhibit(out, flusher, keyring=RING) == bundle


def test_alias_and_key_are_one_to_one(tmp_path: Path) -> None:
    first = _receipt(node_alias="node-01")
    second = _receipt(node_alias="node-02", request_nonce="second")
    _refused_everywhere(
        tmp_path / "key", _exhibit("node-01", "node-02"), (first, second), "bindings conflict"
    )
    shared = _receipt(
        seed=OTHER_SEED, key_id="witness-02", node_alias="node-01", request_nonce="second"
    )
    _refused_everywhere(
        tmp_path / "alias", _exhibit("node-01", "node-01"), (first, shared), "bindings conflict"
    )


def test_expected_bindings_round_trip(tmp_path: Path) -> None:
    first = _receipt()
    second = _receipt(
        seed=OTHER_SEED, key_id="witness-02", node_alias="node-05", request_nonce="second"
    )
    bindings: dict[str, Any] = dict(
        expected_fact_id=first.fact_id,
        expected_base_sha=first.base_sha,
        expected_verify_cmd_sha256=first.verify_cmd_sha256,
        expected_request_nonces=[second.request_nonce, first.request_nonce],
        min_distinct_signers=2,
    )
    out = tmp_path / "signed"
    bundle = export_public_exhibit(
        _exhibit("node-04", "node-05"), out, receipts=(first, second), keyring=RING, **bindings
    )
    assert load_public_exhibit(out, flusher, keyring=RING, **bindings) == bundle


@pytest.mark.parametrize(
    "bindings",
    [
        {"expected_fact_id": "other"},
        {"expected_base_sha": "2" * 40},
        {"expected_verify_cmd_sha256": "2" * 64},
        {"expected_request_nonces": ()},
        {"expected_request_nonces": ["rerun-01"]},
        {"expected_request_nonces": ["rerun-01", "second", "extra"]},
        {"expected_request_nonces": ["rerun-01", "second", "second"]},
        {"min_distinct_signers": 0},
        {"min_distinct_signers": 2},
    ],
)
def test_binding_refusal(tmp_path: Path, bindings: dict[str, Any]) -> None:
    _refused_everywhere(
        tmp_path,
        _exhibit("node-04", "node-04"),
        (_receipt(), _receipt(request_nonce="second")),
        "unexpected|distinct signer",
        **bindings,
    )


def test_empty_receipts_cannot_satisfy_bindings(tmp_path: Path) -> None:
    _refused_everywhere(
        tmp_path,
        _exhibit(check=UNVERIFIED),
        (),
        "at least one public receipt",
        expected_fact_id="fact",
    )
    with pytest.raises(StaticExportError, match="stronger signature check"):
        build_public_exhibit(_exhibit(), receipts=(), keyring=RING)


@pytest.mark.parametrize("owner, alias", [(0, "node-05"), (1, "node-04")])
def test_alias_pin_refusal(tmp_path: Path, owner: int, alias: str) -> None:
    keys = list(RING.keys)
    keys[owner] = keys[owner].model_copy(update={"node_alias": alias})
    _refused_everywhere(
        tmp_path,
        _exhibit(),
        (_receipt(),),
        "signer alias mismatch",
        PinnedKeyring(keys=tuple(keys)),
    )


@pytest.mark.parametrize(
    "value", ["x", "rerun-01", b"x", bytearray(b"x"), {"x": 1}, Counter({"x": 2}), 5, [["x"]], [1]]
)
def test_invalid_nonce_collection(tmp_path: Path, value: object) -> None:
    _refused_everywhere(
        tmp_path,
        _exhibit(),
        (_receipt(request_nonce="x"),),
        "nonce coverage",
        expected_request_nonces=value,
    )


@pytest.mark.parametrize("value", [True, False, 0, -1, 1.0])
def test_invalid_threshold(tmp_path: Path, value: object) -> None:
    _refused_everywhere(
        tmp_path, _exhibit(), (_receipt(),), "distinct signer", min_distinct_signers=value
    )


@pytest.mark.parametrize("first_node", ["node-04", None])
def test_unnamed_rerun_bindings(tmp_path: Path, first_node: str | None) -> None:
    exhibit = _exhibit(first_node, None)
    first = _receipt()
    second = _receipt(
        seed=OTHER_SEED, key_id="witness-02", node_alias="node-05", request_nonce="second"
    )
    out = tmp_path / "valid"
    bundle = export_public_exhibit(
        exhibit, out, receipts=(first, second), keyring=RING, min_distinct_signers=2
    )
    assert load_public_exhibit(out, flusher, keyring=RING, min_distinct_signers=2) == bundle
    _refused_everywhere(
        tmp_path / "repeat",
        exhibit,
        (first, _receipt(request_nonce="second")),
        "distinct signer",
        min_distinct_signers=2,
    )
    _refused_everywhere(
        tmp_path / "key",
        exhibit,
        (first, _receipt(node_alias="node-05", request_nonce="second")),
        "bindings conflict",
        min_distinct_signers=2,
    )
    shared = _receipt(seed=OTHER_SEED, key_id="witness-02", request_nonce="second")
    _refused_everywhere(
        tmp_path / "alias", exhibit, (first, shared), "bindings conflict", min_distinct_signers=2
    )


def test_binding_privacy() -> None:
    with pytest.raises(StaticExportError, match="nonce coverage") as caught:
        build_public_exhibit(
            _exhibit(), receipts=(_receipt(),), keyring=RING, expected_request_nonces=[CANARY]
        )
    _assert_silent(caught.value)


@pytest.mark.parametrize(
    "entry", [build_public_exhibit, export_public_exhibit, load_public_exhibit]
)
def test_unknown_binding(entry: Callable[..., Any], tmp_path: Path) -> None:
    args = (
        (tmp_path, flusher)
        if entry is load_public_exhibit
        else (_exhibit(), tmp_path)
        if entry is export_public_exhibit
        else (_exhibit(),)
    )
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        entry(*args, expected_fact_ids=None)
