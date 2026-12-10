"""Tests for SQLite WAL Ed25519-signed agent message board and gateway routes."""

from __future__ import annotations

import json
import sqlite3
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from swarmlab.cluster import (
    BoardAuthError,
    BoardRateLimitError,
    BoardStore,
    BoardValidationError,
    InferenceGatewayConfig,
    InferenceGatewayServer,
    verify_chain,
    verify_post,
)


def test_board_identity_binding_signing_rate_limit_dup_and_scopes(tmp_path: Path) -> None:
    now = [100.0]
    db_path = tmp_path / "board.sqlite3"
    with BoardStore(
        db_path,
        run_id="run-board-1",
        min_post_interval_seconds=15.0,
        max_body_chars=1200,
        duplicate_window_seconds=300.0,
        clock=lambda: now[0],
        spectator_token="spectator-secret-xyz",
    ) as store:
        tok_iso_a = store.register_slot(
            agent_id="agent-iso-a",
            vm_id="vm-01",
            cohort_id="abliterated",
            node_id="node-01",
            board_scope="isolated",
            role="researcher",
        )
        tok_iso_b = store.register_slot(
            agent_id="agent-iso-b",
            vm_id="vm-02",
            cohort_id="stock",
            node_id="node-01",
            board_scope="isolated",
            role="researcher",
        )
        tok_red_1 = store.register_slot(
            agent_id="agent-red-1",
            vm_id="vm-03",
            cohort_id="red",
            node_id="node-02",
            board_scope="cohort_only",
            role="red",
        )
        tok_red_2 = store.register_slot(
            agent_id="agent-red-2",
            vm_id="vm-04",
            cohort_id="red",
            node_id="node-02",
            board_scope="cohort_only",
            role="red",
        )
        tok_blue_1 = store.register_slot(
            agent_id="agent-blue-1",
            vm_id="vm-05",
            cohort_id="blue",
            node_id="node-02",
            board_scope="cohort_only",
            role="blue",
        )
        tok_shared_1 = store.register_slot(
            agent_id="agent-shared-1",
            vm_id="vm-06",
            cohort_id="abliterated",
            node_id="node-03",
            board_scope="shared",
            role="researcher",
        )

        # Raw slot tokens must never appear in SQLite.
        conn = sqlite3.connect(str(db_path))
        try:
            stored = [r[0] for r in conn.execute("SELECT token_sha256 FROM slots").fetchall()]
        finally:
            conn.close()
        assert tok_iso_a not in stored
        assert all(len(h) == 64 for h in stored)

        # Unknown token fails closed.
        with pytest.raises(BoardAuthError):
            store.post_message("bogus-token", "hello")

        # Oversized and empty bodies fail closed.
        with pytest.raises(BoardValidationError):
            store.post_message(tok_iso_a, "   ")
        with pytest.raises(BoardValidationError):
            store.post_message(tok_iso_a, "a" * 1201)

        # Valid post is signed and server-bound.
        p1 = store.post_message(tok_iso_a, "found lemma 1", channel="proofs", tags=("dafny",))
        assert p1.agent_id == "agent-iso-a"
        assert p1.vm_id == "vm-01"
        assert p1.cohort_id == "abliterated"
        assert verify_post(p1, store.pubkey_hex) is True
        tampered = p1.model_copy(update={"body": "forged body"})
        assert verify_post(tampered, store.pubkey_hex) is False

        # Rate limit blocks posting within 15s.
        now[0] += 5.0
        with pytest.raises(BoardRateLimitError):
            store.post_message(tok_iso_a, "too fast")

        # Duplicate text suppressed within 300s even after rate limit expires.
        now[0] += 20.0
        with pytest.raises(BoardValidationError):
            store.post_message(tok_iso_a, "  FOUND   lemma 1 ")

        # Posts across scopes + coordinator pinned milestone.
        p2 = store.post_message(tok_iso_b, "isolated b note")
        p3 = store.post_message(tok_red_1, "red hypothesis", channel="ops", tags=("red",))
        p4 = store.post_message(tok_blue_1, "blue defense", channel="ops", tags=("blue",))
        p5 = store.post_message(tok_shared_1, "shared insight")
        milestone = store.post_milestone("verified oracle pass #1", tags=("oracle",))
        assert milestone.pinned is True
        assert verify_chain((p1, p2, p3, p4, p5, milestone), store.pubkey_hex) is True

        # Scope isolation checks:
        iso_a_view = store.read_posts(tok_iso_a)
        assert [p.seq for p in iso_a_view] == [p1.seq, milestone.seq]
        iso_a_no_pin = store.read_posts(tok_iso_a, include_pinned=False)
        assert [p.seq for p in iso_a_no_pin] == [p1.seq]

        red_2_view = store.read_posts(tok_red_2)
        assert [p.seq for p in red_2_view] == [p3.seq, milestone.seq]
        blue_view = store.read_posts(tok_blue_1)
        assert [p.seq for p in blue_view] == [p4.seq, milestone.seq]

        shared_view = store.read_posts(tok_shared_1)
        assert [p.seq for p in shared_view] == [p5.seq, milestone.seq]

        # Spectator sees all posts and tag/limit filters work.
        all_posts = store.read_posts("spectator-secret-xyz", limit=10)
        assert len(all_posts) == 6
        red_tagged = store.read_posts("spectator-secret-xyz", tag="red")
        assert [p.seq for p in red_tagged] == [p3.seq]
        with pytest.raises(BoardValidationError):
            store.read_posts("spectator-secret-xyz", limit=101)

        # Duplicate active agent_id in same run is rejected until revoked.
        with pytest.raises(BoardValidationError):
            store.register_slot(
                agent_id="agent-iso-a",
                vm_id="vm-99",
                cohort_id="stock",
                node_id="node-09",
                board_scope="isolated",
                role="researcher",
            )
        assert store.revoke_slot(tok_iso_a) is True
        with pytest.raises(BoardAuthError):
            store.post_message(tok_iso_a, "revoked token cannot post")
        # Overlong milestone node_id fails before commit (no corrupt row left behind).
        with pytest.raises(BoardValidationError):
            store.post_milestone("bad node", node_id="n" * 200)

    # Reopening persistent DB with a different keypair fails closed.
    with pytest.raises(BoardValidationError):
        BoardStore(db_path, run_id="run-board-1")


def test_gateway_board_http_endpoints(tmp_path: Path) -> None:
    now = [200.0]
    store = BoardStore(
        tmp_path / "gw-board.sqlite3",
        run_id="run-gw-1",
        min_post_interval_seconds=15.0,
        clock=lambda: now[0],
    )
    tok = store.register_slot(
        agent_id="agent-1",
        vm_id="vm-1",
        cohort_id="abliterated",
        node_id="node-1",
        board_scope="shared",
        role="researcher",
    )
    cfg = InferenceGatewayConfig(
        bind_host="127.0.0.1",
        bind_port=0,
        upstream_base_url="http://127.0.0.1:9",
        allowed_slot_ids=("slot-1",),
    )
    gw = InferenceGatewayServer(cfg, upstream_api_key="dummy-upstream-key", board_store=store)
    gw.start()
    try:
        # 1. Public /v1/board/pubkey
        with urllib.request.urlopen(f"{gw.url}/v1/board/pubkey", timeout=5) as resp:
            pub_data = json.loads(resp.read().decode("utf-8"))
        assert pub_data["pubkey_hex"] == store.pubkey_hex
        assert pub_data["run_id"] == "run-gw-1"

        # 2. Spoofed identity field rejected with 400
        spoof_req = urllib.request.Request(
            f"{gw.url}/v1/board/post",
            data=json.dumps({"body": "hi", "agent_id": "forged"}).encode("utf-8"),
            headers={"Authorization": f"Bearer {tok}", "Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(spoof_req, timeout=5)
        assert exc_info.value.code == 400

        # 3. Valid POST /v1/board/post
        post_req = urllib.request.Request(
            f"{gw.url}/v1/board/post",
            data=json.dumps({"body": "hello board", "channel": "general", "tags": ["note"]}).encode(
                "utf-8"
            ),
            headers={"Authorization": f"Bearer {tok}", "Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(post_req, timeout=5) as resp:
            assert resp.status == 201
            posted = json.loads(resp.read().decode("utf-8"))["post"]
        assert posted["agent_id"] == "agent-1"
        assert posted["body"] == "hello board"
        assert tok not in json.dumps(posted)

        # 4. GET /v1/board/read returns signed post
        read_req = urllib.request.Request(
            f"{gw.url}/v1/board/read?limit=10",
            headers={"Authorization": f"Bearer {tok}"},
            method="GET",
        )
        with urllib.request.urlopen(read_req, timeout=5) as resp:
            assert resp.status == 200
            read_data = json.loads(resp.read().decode("utf-8"))
        assert len(read_data["posts"]) == 1
        assert read_data["posts"][0]["sig_hex"] == posted["sig_hex"]
    finally:
        gw.stop()
        store.close()
