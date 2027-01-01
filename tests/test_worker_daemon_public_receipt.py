"""Offline HTTP tests with the jailed pool and one-shot runner doubles."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
from collections.abc import Generator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import Mock

import pytest

from swarmlab.cluster import worker_daemon as wd
from swarmlab.contracts.mission_control import scan_public_payload
from swarmlab.contracts.public_receipt import (
    PinnedKeyring,
    PublicWitnessPayload,
    PublicWitnessReceipt,
    canonical_public_receipt_bytes,
    sign_public_witness_receipt,
    verify_public_witness_receipt,
)
from swarmlab.dashboard import StaticExportError, build_public_exhibit
from swarmlab.harness.live_agent import parse_verify_envelope
from swarmlab.sandbox.firecracker import CommandResult, RunReceipt
from test_firecracker_cluster import TEST_TOKEN, api, backend, init_mirror, pool
from test_public_exhibit_receipt_wiring import KEY_ID, OTHER_SEED, RING, SEED, _exhibit, _pin
from test_run1_staging import PATCH, CreateSpy

pytestmark = pytest.mark.slow

NONCE = "fresh-challenge-001"
PUBLIC = {"fact_id": "fact-fp2-node-04", "attempt_public_id": "60f7f2e0b526"}
RESULT = CommandResult(
    exit_code=0, stdout="stdout-canary", stderr="stderr-canary", elapsed_ms=2, guest_uid=1000
)


def _key(root: Path) -> Path:
    path = root / "fixture"
    path.write_bytes(SEED)
    path.chmod(0o600)
    return path


@contextmanager
def _worker(
    monkeypatch: pytest.MonkeyPatch,
    *,
    configured: bool = True,
    jailed: bool = True,
    node: str | None = "private.example",
    key_id: str = KEY_ID,
) -> Generator[tuple[wd.ClusterWorkerDaemon, CreateSpy, dict[str, object]]]:
    with tempfile.TemporaryDirectory(prefix="pub-") as tmp:
        root = Path(tmp)
        p = pool(root, monkeypatch)
        bare, sha = init_mirror(root / "repos" / "mirror")
        spy = CreateSpy(p, monkeypatch, verify_reply=RESULT)
        monkeypatch.setattr(p, "create", spy)
        daemon = wd.ClusterWorkerDaemon(
            port=0,
            token=TEST_TOKEN,
            pool=p,
            backend=backend(root),
            node=node,
            repo_root=bare.parent,
            patch_paths=("a.txt",),
            min_host_free_mem_mib=0,
            min_ramdisk_free_mib=0,
            jailed_verify=jailed,
            witness_key_path=_key(root),
            witness_node_alias="node-04" if configured else None,
            witness_key_id=key_id if configured else None,
        )
        daemon.start()
        try:
            yield (
                daemon,
                spy,
                dict(
                    repo_path=str(bare),
                    base_sha=sha,
                    patch=PATCH,
                    vcpus=1,
                    mem_mib=256,
                    verify_cmd="python3 check.py",
                    request_nonce=NONCE,
                    public_receipt=PUBLIC,
                ),
            )
        finally:
            daemon.close()


def _post(daemon: wd.ClusterWorkerDaemon, request: dict[str, object]) -> dict[str, object]:
    code, reply = api(daemon, "POST", "/v1/verify", request)
    assert code == 200, reply
    return reply


def test_publish(monkeypatch: pytest.MonkeyPatch) -> None:
    with _worker(monkeypatch) as (daemon, _, request):
        before = datetime.now(UTC)
        reply = _post(daemon, request)
        wire = reply.pop("public_receipt")
        assert isinstance(wire, str)
        parse_verify_envelope(reply)
        record = PublicWitnessReceipt.model_validate_json(wire)
        assert before <= datetime.fromisoformat(record.issued_at) <= datetime.now(UTC)
        assert wire.encode() == canonical_public_receipt_bytes(record)
        assert record.base_sha == request["base_sha"]
        assert record.patch_sha256 == hashlib.sha256(PATCH.encode()).hexdigest()
        assert record.verify_cmd_sha256 == hashlib.sha256(b"python3 check.py").hexdigest()
        assert record.fact_id == PUBLIC["fact_id"] and record.node_alias == "node-04"
        assert not scan_public_payload(record)
        runner = RunReceipt.model_validate(reply["runner_receipt"])
        assert runner.stdout == RESULT.stdout and runner.stderr == RESULT.stderr
        for text in (
            daemon.node,
            daemon.daemon_id,
            runner.run_id,
            str(request["repo_path"]),
            runner.stdout,
            runner.stderr,
            SEED.hex(),
        ):
            assert text not in wire
        verify_public_witness_receipt(
            wire, RING, require_pass=True, require_sealed=True, expected_request_nonce=NONCE
        )
        exhibit = _exhibit().model_copy(update={"patch_sha256": record.patch_sha256})
        build_public_exhibit(exhibit, receipts=[wire.encode()], keyring=RING, require_signed=True)
        with pytest.raises(StaticExportError, match="share one request nonce"):
            build_public_exhibit(exhibit, receipts=[record, record], keyring=RING)
        subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                """
import json, sys
from swarmlab.contracts.public_receipt import PinnedKeyring, verify_public_witness_receipt
wire, pins = json.load(sys.stdin)
verify_public_witness_receipt(wire, PinnedKeyring.model_validate({"keys": tuple(pins)}), require_pass=True)
""",
            ],
            input=json.dumps([wire, RING.model_dump()["keys"]]),
            text=True,
            check=True,
        )
        for pin in (_pin(OTHER_SEED), _pin(status="revoked")):
            with pytest.raises(ValueError):
                verify_public_witness_receipt(wire, PinnedKeyring(keys=(pin,)))
        with pytest.raises(ValueError, match="nonce"):
            verify_public_witness_receipt(wire, RING, expected_request_nonce=NONCE + "x")
        changes: dict[str, object] = dict(
            schema="other",
            key_id="other",
            node_alias="node-05",
            attempt_public_id="a" * 12,
            fact_id="other",
            base_sha="a" * 40,
            patch_sha256="a" * 64,
            verify_cmd_sha256="a" * 64,
            outcome="fail",
            sealed_sandbox=False,
            dvr_manifest_sha256="b" * 64,
            issued_at="2001-01-01T00:00:00Z",
            request_nonce=NONCE + "x",
            signature_hex="a" * 128,
        )
        fields = record.model_dump()
        assert changes.keys() == fields.keys()
        for key, value in changes.items():
            assert fields[key] != value
            ring = PinnedKeyring(keys=(_pin(key_id="other"),)) if key == "key_id" else RING
            with pytest.raises(ValueError):
                verify_public_witness_receipt({**fields, key: value}, ring)


def test_private_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    with _worker(monkeypatch, jailed=False) as (daemon, _, request):
        # An unjailed one-shot has no security acceptance. Never upgrade it.
        public = _post(daemon, request)
        assert public.pop("public_receipt") is None
        assert public.pop("public_receipt_error") == "projection_failed"
        del request["public_receipt"]
        request["patch"] = ""
        private = _post(daemon, request)
        parse_verify_envelope(private)
        assert private.keys() == public.keys()
        request["public_receipt"] = PUBLIC
        repeated = _post(daemon, request)
        del repeated["public_receipt"], repeated["public_receipt_error"]
        assert private == repeated
        del request["public_receipt"], request["request_nonce"]
        unsigned = _post(daemon, request)
        parse_verify_envelope(unsigned)
        assert unsigned.keys() == private.keys() - {
            "request_nonce",
            "signature_hex",
            "signer_pubkey_hex",
            "envelope_signature_hex",
        }


def test_failed_verdict(monkeypatch: pytest.MonkeyPatch) -> None:
    with _worker(monkeypatch) as (daemon, spy, request):
        request["public_receipt"] = {**PUBLIC, "dvr_manifest_sha256": "c" * 64}
        request["metric_key"] = "missing"
        for code in (0, 1):
            spy.verify_reply = RESULT.model_copy(update={"exit_code": code})
            wire = _post(daemon, request)["public_receipt"]
            assert isinstance(wire, str)
            record = PublicWitnessReceipt.model_validate_json(wire)
            assert record.outcome == "fail" and record.dvr_manifest_sha256 == "c" * 64
            verify_public_witness_receipt(wire, RING, expected_request_nonce=NONCE)
            with pytest.raises(ValueError, match="policy"):
                verify_public_witness_receipt(wire, RING, require_pass=True)


def _watch_resources(daemon: wd.ClusterWorkerDaemon, monkeypatch: pytest.MonkeyPatch) -> list[Mock]:
    calls: list[Mock] = []
    for owner, name in (
        (daemon, "_acquire"),
        (daemon, "_reserve_resources"),
        (daemon, "_reserve_gpu"),
        (daemon, "_workspace"),
        (daemon.pool, "claim_staging"),
    ):
        watch = Mock(wraps=getattr(owner, name))
        monkeypatch.setattr(owner, name, watch)
        calls.append(watch)
    return calls


def test_preflight(monkeypatch: pytest.MonkeyPatch) -> None:
    with _worker(monkeypatch) as (daemon, spy, request):
        resources = _watch_resources(daemon, monkeypatch)
        bad: list[dict[str, object]] = [
            {"request_nonce": "fresh-challenge-" + suffix} for suffix in ("sk-", "npm_", "pypi-")
        ]
        bad.extend(
            [
                {"request_nonce": None},
                {"base_sha": None},
                {"hostile_parent_nonce": NONCE},
                {"request_nonce": "localhost-12345678"},
                {"request_nonce": "bad!"},
                {"request_nonce": daemon.daemon_id},
                {"public_receipt": None},
            ]
        )
        for change in (
            {"node_alias": "node-03"},
            {"key_id": "other"},
            {"fact_id": "daemon-private"},
            {"fact_id": "sk" + "-proj-canary123456"},
            {"fact_id": "/private"},
            {"attempt_public_id": daemon.daemon_id},
            {"attempt_public_id": "short"},
            {"dvr_manifest_sha256": "bad"},
        ):
            bad.append({"public_receipt": {**PUBLIC, **change}})
        for invalid in bad:
            assert api(daemon, "POST", "/v1/verify", {**request, **invalid}) == (
                400,
                {"error": "invalid request"},
            )
            assert not spy.calls
            for watch in resources:
                watch.assert_not_called()
        assert _post(daemon, request)["public_receipt"]
        assert all(watch.called for watch in resources)
    with _worker(monkeypatch, configured=False) as (daemon, spy, request):
        resources = _watch_resources(daemon, monkeypatch)
        assert api(daemon, "POST", "/v1/verify", request) == (400, {"error": "invalid request"})
        assert not spy.calls
        for watch in resources:
            watch.assert_not_called()


def test_private_labels(monkeypatch: pytest.MonkeyPatch) -> None:
    # Hex node names exercise the attempt ID check without failing its pattern.
    with _worker(monkeypatch, node="ABCDEF12") as (daemon, spy, request):
        resources = _watch_resources(daemon, monkeypatch)
        for name in (daemon.node, daemon.daemon_id):
            for field in ("fact_id", "attempt_public_id", "request_nonce"):
                # Also try valid lowercase hex: uppercase attempt IDs fail v1 syntax alone.
                pad = "0123456789"
                values = [
                    value
                    for private in {name.lower(), name.swapcase()}
                    for value in (private + pad, pad + private + pad, pad + private)
                ]
                for value in values:
                    changes = (
                        {field: value}
                        if field == "request_nonce"
                        else {"public_receipt": {**PUBLIC, field: value}}
                    )
                    assert api(daemon, "POST", "/v1/verify", {**request, **changes}) == (
                        400,
                        {"error": "invalid request"},
                    )
        assert not spy.calls
        for watch in resources:
            watch.assert_not_called()
        request["public_receipt"] = {**PUBLIC, "fact_id": "fact-on-abcdef13"}
        assert _post(daemon, request)["public_receipt"]


def test_public_node_exception(monkeypatch: pytest.MonkeyPatch) -> None:
    with _worker(monkeypatch, node="NODE-04") as (daemon, spy, request):
        assert (
            api(
                daemon, "POST", "/v1/verify", {**request, "request_nonce": "x-" + daemon.daemon_id}
            )[0]
            == 400
        )
        assert not spy.calls
        request["request_nonce"] = "fresh-challenge-node-04"
        assert _post(daemon, request)["public_receipt"]


@pytest.mark.parametrize("run_id", ["Fp2-NoDe", "Fp2_NoDe", "Node-04"])
def test_private_run_id(monkeypatch: pytest.MonkeyPatch, run_id: str) -> None:
    with _worker(monkeypatch, node="NODE-04") as (daemon, _, request):

        def measured(**fields: object) -> RunReceipt:
            return RunReceipt.model_validate({**fields, "run_id": run_id})

        monkeypatch.setattr(wd, "RunReceipt", measured)
        reply = _post(daemon, request)
        assert reply.pop("public_receipt") is None
        assert reply.pop("public_receipt_error") == "private_identifier"
        parse_verify_envelope(reply)


HOST = "KiLn-7.internal.example"
HEX_HOST = "ABCDEF12.internal.example"
ALIAS_HOST = "Node-04.internal.example"


@pytest.mark.parametrize(
    ("node", "fields", "refused", "accepted"),
    [
        # None takes the name from gethostname().
        (None, ("fact_id", "request_nonce"), ("kiln-7",), ("kiln-8",)),
        (
            HOST,
            ("fact_id", "request_nonce"),
            ("kiln-7", "KILN_7", "kiln_7_internal-example"),
            ("kiln7", "kiln-8", "kil-n-7", "internal-example", "example"),
        ),
        ("kiln_7", ("fact_id", "request_nonce"), ("kiln-7", "Kiln_7"), ("kiln7",)),
        ("kiln-7", ("fact_id", "request_nonce"), ("kiln_7",), ("kiln7",)),
        ("kiln-7.", ("fact_id", "request_nonce"), ("kiln-7",), ("kiln7",)),
        # Attempt IDs are lowercase hex, so only a hex name can occur in one.
        (HEX_HOST, ("attempt_public_id",), ("abcdef12",), ("abcdef13",)),
        # The first label equals the alias and is public, the full name is not.
        (
            ALIAS_HOST,
            ("fact_id", "request_nonce"),
            ("node-04-internal-example", "NODE_04_internal_EXAMPLE"),
            ("node-04", "NODE_04", "node-04-internal"),
        ),
        ("node-04.", ("fact_id", "request_nonce"), (), ("node-04",)),
        # Only a whole address is private. ':' cannot occur in a label.
        ("10.0.0.5", ("fact_id", "request_nonce"), ("10-0-0-5", "10_0_0_5"), ("10", "10-0-0-6")),
        ("fd00::7", ("fact_id", "request_nonce"), (), ("fd00", "fd00-7")),
    ],
)
def test_host_labels(
    monkeypatch: pytest.MonkeyPatch,
    node: str | None,
    fields: tuple[str, ...],
    refused: tuple[str, ...],
    accepted: tuple[str, ...],
) -> None:
    monkeypatch.setattr(wd.socket, "gethostname", lambda: HOST)
    with _worker(monkeypatch, node=node) as (daemon, spy, request):
        assert daemon.node == (node or HOST)
        resources = _watch_resources(daemon, monkeypatch)

        def change(field: str, value: str) -> dict[str, object]:
            if field == "request_nonce":
                return {**request, field: value}
            return {**request, "public_receipt": {**PUBLIC, field: value}}

        def values(field: str, name: str) -> tuple[str, ...]:
            pad = "3456789012345678"
            gap = "" if field == "attempt_public_id" else "-"
            return (name + gap + pad, pad + gap + name + gap + pad, pad + gap + name)

        for field in fields:
            for value in (v for name in refused for v in values(field, name)):
                assert api(daemon, "POST", "/v1/verify", change(field, value)) == (
                    400,
                    {"error": "invalid request"},
                ), value
        assert not spy.calls
        for watch in resources:
            watch.assert_not_called()
        for field in fields:
            for name in accepted:
                value = values(field, name)[1]
                wire = _post(daemon, change(field, value))["public_receipt"]
                assert isinstance(wire, str) and value in wire


def test_host_startup(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(wd.socket, "gethostname", lambda: HOST)
    for node, key_id in (
        (None, "key-kiln-7"),
        (HOST, "kiln-7-key"),
        (HOST, "key_kiln_7_extra"),
        ("kiln_7", "key-kiln-7"),
        (ALIAS_HOST, "key-node-04-internal-example"),
        ("10.0.0.5", "key-10-0-0-5"),
        # A short first label can occur in the alias or an ordinary key ID.
        ("node.internal.example", KEY_ID),
        ("e.internal.example", KEY_ID),
        # Only equality with the alias makes a form public.
        ("node_04", KEY_ID),
    ):
        with (
            pytest.raises(ValueError, match="invalid public Witness identity"),
            _worker(monkeypatch, node=node, key_id=key_id),
        ):
            pytest.fail(f"{node} started with {key_id}")
    for node, key_id in (
        (HOST, "key-kiln7-internal"),
        (ALIAS_HOST, "key-node-04"),
        ("10.0.0.5", "key-10"),
        ("fd00::7", "key-fd00"),
    ):
        with _worker(monkeypatch, node=node, key_id=key_id) as (daemon, _, _):
            assert daemon.node == node


def test_private_manifest_digest(monkeypatch: pytest.MonkeyPatch) -> None:
    with _worker(monkeypatch, node=HEX_HOST) as (daemon, spy, request):
        resources = _watch_resources(daemon, monkeypatch)
        name = daemon.daemon_id
        for digest in (name * 2, name + "0" * 32, "0" * 16 + name + "0" * 16, "0" * 32 + name):
            request["public_receipt"] = {**PUBLIC, "dvr_manifest_sha256": digest}
            assert api(daemon, "POST", "/v1/verify", request) == (400, {"error": "invalid request"})
        assert not spy.calls
        for watch in resources:
            watch.assert_not_called()
        # Digests may contain a hex node name by chance.
        request["public_receipt"] = {**PUBLIC, "dvr_manifest_sha256": "abcdef12" * 8}
        assert _post(daemon, request)["public_receipt"]


def test_finished_record(monkeypatch: pytest.MonkeyPatch) -> None:
    with _worker(monkeypatch, node=HOST) as (daemon, _, request):
        for change in (
            {"fact_id": "fact-on-kiln_7"},
            {"request_nonce": "fresh-challenge-kiln-7"},
            {"dvr_manifest_sha256": daemon.daemon_id * 2},
        ):

            def changed(
                payload: PublicWitnessPayload,
                *,
                seed: bytes,
                key_id: str,
                update: dict[str, str] = change,
            ) -> PublicWitnessReceipt:
                return sign_public_witness_receipt(
                    payload.model_copy(update=update), seed=seed, key_id=key_id
                )

            with monkeypatch.context() as patch:
                patch.setattr(wd, "sign_public_witness_receipt", changed)
                reply = _post(daemon, request)
            assert reply.pop("public_receipt") is None
            assert reply.pop("public_receipt_error") == "private_identifier"
            parse_verify_envelope(reply)
        assert _post(daemon, request)["public_receipt"]


def test_host_names_without_public_receipt(monkeypatch: pytest.MonkeyPatch) -> None:
    for node, configured in ((HOST, True), ("e.internal.example", False)):
        with _worker(monkeypatch, node=node, configured=configured) as (daemon, _, request):
            del request["public_receipt"]
            request["request_nonce"] = "fresh-challenge-kiln-7-" + daemon.daemon_id
            reply = _post(daemon, request)
            parse_verify_envelope(reply)
            assert reply["node"] == node and not {"public_receipt", "public_receipt_error"} & set(
                reply
            )


def test_startup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    key = _key(tmp_path)
    p = pool(tmp_path, monkeypatch)
    for path, alias, key_id in (
        (None, "node-04", KEY_ID),
        (key, None, KEY_ID),
        (key, "node-04", None),
        (key, "node-00", KEY_ID),
        (key, "node-04", "BAD"),
        (key, "node-04", "daemon-private"),
        (key, "node-04", ""),
        (key, "", KEY_ID),
    ):
        with pytest.raises(ValueError, match="public"):
            wd.ClusterWorkerDaemon(
                port=0,
                token=TEST_TOKEN,
                pool=p,
                witness_key_path=path,
                witness_node_alias=alias,
                witness_key_id=key_id,
            )

    for node, key_id in (("KiLn-7", "key-kiln-7-extra"), ("ODE-0", KEY_ID)):
        with pytest.raises(ValueError, match="public"):
            wd.ClusterWorkerDaemon(
                port=0,
                token=TEST_TOKEN,
                pool=p,
                node=node,
                witness_key_path=key,
                witness_node_alias="node-04",
                witness_key_id=key_id,
            )
    with pytest.raises(ValueError, match="public"):
        wd.ClusterWorkerDaemon(
            port=0,
            token=TEST_TOKEN,
            pool=p,
            witness_keypair=wd.generate_keypair(),
            witness_node_alias="node-04",
            witness_key_id=KEY_ID,
        )


def test_withheld(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    with _worker(monkeypatch) as (daemon, spy, request):

        def withheld(reason: str, error: str = "ValueError") -> None:
            reply = _post(daemon, request)
            assert reply.pop("public_receipt") is None
            assert reply.pop("public_receipt_error") == reason
            assert reply["signature_hex"] and reply["envelope_signature_hex"]
            parse_verify_envelope(reply)
            assert f"public receipt withheld: {reason} {error}" in caplog.messages
            assert "exception-canary" not in caplog.text
            caplog.clear()

        spy.verify_reply = None
        spy.timeout = True
        withheld("projection_failed")
        spy.timeout = False
        spy.verify_reply = RESULT
        spy.clean = False
        withheld("projection_failed")
        spy.clean = True
        for name, reason in (
            ("project_from_witness_fields", "projection_failed"),
            ("sign_public_witness_receipt", "signing_failed"),
            ("canonical_public_receipt_bytes", "signing_failed"),
            ("verify_public_witness_receipt", "self_check_failed"),
        ):
            with monkeypatch.context() as patch:
                patch.setattr(wd, name, Mock(side_effect=RuntimeError("exception-canary")))
                withheld(reason, "RuntimeError")


def test_worker_flags(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    factory = Mock()
    monkeypatch.setattr(wd, "ClusterWorkerDaemon", factory)
    monkeypatch.setattr(wd.threading, "Event", Mock())
    monkeypatch.setattr(wd.signal, "signal", Mock())
    monkeypatch.setenv("SWARMLAB_WORKER_TOKEN", TEST_TOKEN)
    monkeypatch.setenv("SWARMLAB_WITNESS_KEY_FILE", str(tmp_path / "key"))
    monkeypatch.setenv("SWARMLAB_WITNESS_KEY_ID", KEY_ID)
    monkeypatch.setenv("SWARMLAB_WITNESS_NODE_ALIAS", "node-04")
    args = ["--ramdisk", str(tmp_path)]
    assert wd.main(args) == 0
    assert factory.call_args.kwargs["witness_key_id"] == KEY_ID
    assert factory.call_args.kwargs["witness_node_alias"] == "node-04"
    assert factory.call_args.kwargs["witness_key_path"] == tmp_path / "key"
    assert wd.main([*args, "--witness-key-id", "another", "--witness-node-alias", "node-05"]) == 0
    assert factory.call_args.kwargs["witness_key_id"] == "another"
    assert factory.call_args.kwargs["witness_node_alias"] == "node-05"
    for name in ("KEY_ID", "NODE_ALIAS", "KEY_FILE"):
        monkeypatch.setenv("SWARMLAB_WITNESS_" + name, "")
    assert wd.main(args) == 0
    assert factory.call_args.kwargs["witness_key_id"] is None
    assert factory.call_args.kwargs["witness_node_alias"] is None
    assert factory.call_args.kwargs["witness_key_path"] is None
    assert wd.main([*args, "--witness-key-id", "", "--witness-node-alias", ""]) == 0
    assert factory.call_args.kwargs["witness_key_id"] == ""
    assert factory.call_args.kwargs["witness_node_alias"] == ""
