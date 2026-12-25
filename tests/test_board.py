"""Tests for SQLite WAL Ed25519-signed agent message board and gateway routes."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import urllib.error
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest

from swarmlab.cluster import (
    BoardAuthError,
    BoardRateLimitError,
    BoardStore,
    BoardValidationError,
    CoordinatorStateStore,
    InferenceGatewayConfig,
    InferenceGatewayServer,
    ShardPlacement,
    generate_keypair,
    verify_chain,
    verify_page,
    verify_post,
)
from swarmlab.cluster.board import BoardIntegrityError, BoardPost, verify_cross_run_page
from swarmlab.cluster.ed25519 import Ed25519KeyPair
from swarmlab.cluster.fleet_board import BoardEpisode, FleetBoard, FleetBoardConfig
from swarmlab.cluster.fleet_runner import FleetConfig, FleetRunner, FleetTask
from swarmlab.contracts import MetricDirection, ProblemSpec, VerifierSpec
from swarmlab.contracts.cohort import BoardScope
from swarmlab.harness.live_agent import RepoSource, sanitize_untrusted_hint
from test_fleet_dvr_board import CHECK_PY, NoteChat, _git
from test_live_agent_and_rlvr import WORKER_TOKEN, FakeWorker


def _shard(run: str, node: str, cohort: str, index: int, count: int = 1) -> ShardPlacement:
    return ShardPlacement(
        run_id=run,
        node_id=node,
        cohort_id=cohort,
        slot_start=index,
        slot_count=count,
        budget_cap_micros=10,
        estimated_ram_gib=1,
        cgroup_cpu_weight=100,
        cgroup_cpu_quota_pct=100,
    )


def _lease(
    coord: CoordinatorStateStore,
    run: str,
    lease: str,
    agent: str,
    vm: str,
    cohort: str,
    node: str,
    index: int,
    expiry: float = 1000.0,
) -> None:
    coord.acquire_lease(
        lease_id=lease,
        run_id=run,
        agent_id=agent,
        vm_id=vm,
        node_id=node,
        cohort_id=cohort,
        slot_index=index,
        expires_at=datetime.fromtimestamp(expiry, UTC),
    )


def test_board_identity_binding_signing_rate_limit_dup_and_scopes(tmp_path: Path) -> None:
    now = [100.0]
    db_path = tmp_path / "board.sqlite3"
    with (
        CoordinatorStateStore(db_path, clock=lambda: now[0]) as coord,
        BoardStore(
            db_path,
            run_id="run-board-1",
            min_post_interval_seconds=15.0,
            max_body_chars=1200,
            duplicate_window_seconds=300.0,
            clock=lambda: now[0],
            spectator_token="spectator-secret-xyz",
        ) as store,
    ):
        coord.register_placements(
            [
                _shard(store.run_id, "node-01", "abliterated", 1),
                _shard(store.run_id, "node-01", "stock", 2),
                _shard(store.run_id, "node-02", "red", 3, 2),
                _shard(store.run_id, "node-02", "blue", 5),
                _shard(store.run_id, "node-03", "abliterated", 6),
            ]
        )
        for index, (agent, cohort, node) in enumerate(
            (
                ("agent-iso-a", "abliterated", "node-01"),
                ("agent-iso-b", "stock", "node-01"),
                ("agent-red-1", "red", "node-02"),
                ("agent-red-2", "red", "node-02"),
                ("agent-blue-1", "blue", "node-02"),
                ("agent-shared-1", "abliterated", "node-03"),
            ),
            start=1,
        ):
            _lease(coord, store.run_id, f"l{index}", agent, f"vm-0{index}", cohort, node, index)
        tok_iso_a = store.register_slot(
            lease_id="l1",
            agent_id="agent-iso-a",
            vm_id="vm-01",
            cohort_id="abliterated",
            node_id="node-01",
            board_scope="isolated",
            role="researcher",
        )
        tok_iso_b = store.register_slot(
            lease_id="l2",
            agent_id="agent-iso-b",
            vm_id="vm-02",
            cohort_id="stock",
            node_id="node-01",
            board_scope="isolated",
            role="researcher",
        )
        tok_red_1 = store.register_slot(
            lease_id="l3",
            agent_id="agent-red-1",
            vm_id="vm-03",
            cohort_id="red",
            node_id="node-02",
            board_scope="cohort_only",
            role="red",
        )
        tok_red_2 = store.register_slot(
            lease_id="l4",
            agent_id="agent-red-2",
            vm_id="vm-04",
            cohort_id="red",
            node_id="node-02",
            board_scope="cohort_only",
            role="red",
        )
        tok_blue_1 = store.register_slot(
            lease_id="l5",
            agent_id="agent-blue-1",
            vm_id="vm-05",
            cohort_id="blue",
            node_id="node-02",
            board_scope="cohort_only",
            role="blue",
        )
        tok_shared_1 = store.register_slot(
            lease_id="l6",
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
        history = (p1, p2, p3, p4, p5, milestone)
        checkpoint = store.checkpoint()
        assert verify_chain(history, store.pubkey_hex, checkpoint)
        for incomplete in (
            history[1:],
            history[:-1],
            (p1, *history[2:]),
            (),
            (p2, p1, *history[2:]),
        ):
            assert not verify_chain(incomplete, store.pubkey_hex, checkpoint)
        assert verify_page((p1, milestone), store.pubkey_hex)
        wrong_tip = checkpoint.model_copy(update={"head_sha256": "0" * 64})
        assert not verify_chain(history, store.pubkey_hex, wrong_tip)
        assert not verify_post(
            p2.model_copy(update={"prev_post_sha256": "0" * 64}), store.pubkey_hex
        )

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
                lease_id="l1",
                agent_id="agent-iso-a",
                vm_id="vm-01",
                cohort_id="abliterated",
                node_id="node-01",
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


def test_gateway_board_http_endpoints(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    now = [200.0]
    coord = CoordinatorStateStore(tmp_path / "gw-board.sqlite3", clock=lambda: now[0])
    coord.register_placements([_shard("run-gw-1", "node-1", "abliterated", 0)])
    _lease(coord, "run-gw-1", "l1", "agent-1", "vm-1", "abliterated", "node-1", 0)
    store = BoardStore(
        tmp_path / "gw-board.sqlite3",
        run_id="run-gw-1",
        min_post_interval_seconds=15.0,
        clock=lambda: now[0],
    )
    tok = store.register_slot(
        lease_id="l1",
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
    upstream = Mock(side_effect=AssertionError("board route escaped gateway"))
    monkeypatch.setattr(gw, "forward_to_upstream", upstream)
    gw.start()
    try:
        for path, method, code in (
            ("/v1/board", "POST", 404),
            ("/v1/board/unknown", "GET", 404),
            ("/v1/board/oops", "POST", 404),
            ("/v1/board%2Fother", "GET", 404),
            ("/v1//board/oops", "POST", 404),
            ("/v1/board/post", "GET", 405),
            ("/v1/board/pubkey", "POST", 405),
            ("/v1/board/read", "DELETE", 405),
            ("/v1/board/post", "PATCH", 405),
        ):
            req = urllib.request.Request(
                gw.url + path,
                method=method,
                headers={"Authorization": f"Bearer {gw.slot_token('slot-1')}"},
            )
            with pytest.raises(urllib.error.HTTPError) as error:
                urllib.request.urlopen(req, timeout=5)
            assert error.value.code == code
        upstream.assert_not_called()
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
        coord.close()


def test_lease_fencing_and_latest_window(tmp_path: Path) -> None:
    path = tmp_path / "shared.db"
    now = [100.0]
    key = generate_keypair()
    with CoordinatorStateStore(path, clock=lambda: now[0]) as coord:
        coord.register_placements([_shard("run", "node", "research", 0)])

        def issue(board: BoardStore, generation: str, expiry: float) -> str:
            _lease(coord, "run", generation, "a", "vm", "research", "node", 0, expiry)
            return board.register_slot(
                lease_id=generation,
                vm_id="vm",
                agent_id="a",
                node_id="node",
                cohort_id="research",
                role="researcher",
                board_scope="shared",
            )

        def denied(board: BoardStore, token: str) -> None:
            assert board.resolve_slot(token) is None
            with pytest.raises(BoardAuthError):
                board.read_posts(token)
            with pytest.raises(BoardAuthError):
                board.post_message(token, "denied")

        with BoardStore(
            path, run_id="run", keypair=key, clock=lambda: now[0], min_post_interval_seconds=0
        ) as board:
            first = issue(board, "first", 200)
            assert coord.release_lease("first")
            denied(board, first)
            second = issue(board, "second", 100.5)
            now[0] = 100.499999
            assert board.resolve_slot(second) and coord.active_leases("run")
            now[0] = 100.5
            assert not coord.active_leases("run")
            denied(board, second)
            third = issue(board, "third", 201)
            denied(board, second)
            pin = board.post_milestone("pin")
            rows = [board.post_message(third, str(i)) for i in range(30)]
            assert board.read_posts(third) == (pin, *rows[-25:])
            assert board.read_posts(third, since_seq=0, limit=2) == (pin, rows[0])
            head = board.checkpoint()
        with BoardStore(path, run_id="run", keypair=key, clock=lambda: now[0]) as restarted:
            denied(restarted, third)
            assert restarted.checkpoint() == head
            assert coord.release_lease("third")
            fourth = issue(restarted, "fourth", 201)
            with CoordinatorStateStore(path, clock=lambda: now[0]) as new_owner:
                assert not new_owner.active_leases("run")
                denied(restarted, fourth)


@pytest.mark.parametrize(("before", "after"), [(0, 1), (1, 0)])
def test_moving_shard_retires_displaced_board_generation(
    tmp_path: Path, before: int, after: int
) -> None:
    path = tmp_path / "move.db"
    with (
        CoordinatorStateStore(path, clock=lambda: 100) as coord,
        BoardStore(path, run_id="run", clock=lambda: 100, min_post_interval_seconds=0) as board,
    ):

        def issue(generation: str, index: int) -> str:
            _lease(coord, "run", generation, generation, generation, "research", "node", index)
            return board.register_slot(
                lease_id=generation,
                vm_id=generation,
                agent_id=generation,
                node_id="node",
                cohort_id="research",
                role="researcher",
                board_scope="shared",
            )

        coord.register_placements([_shard("run", "node", "research", before)])
        old = issue("first", before)
        first_post = board.post_message(old, "before move")
        assert board.read_posts(old) == (first_post,)

        # An expansion retains the in-range generation. Narrowing to the new slot fences it.
        coord.register_placements([_shard("run", "node", "research", 0, 2)])
        assert board.read_posts(old) == (first_post,)
        coord.register_placements([_shard("run", "node", "research", after)])
        assert coord.active_leases("run") == ()
        new = issue("second", after)
        with pytest.raises(BoardAuthError):
            board.read_posts(old)
        with pytest.raises(BoardAuthError):
            board.post_message(old, "stale write")
        second_post = board.post_message(new, "after move")
        assert board.read_posts(new) == (first_post, second_post)


# -- cross-run cohort memory ----------------------------------------------

# Schema of board databases written before cross-run reads existed.
_EXISTING_SCHEMA = f"""
CREATE TABLE board_meta (run_id TEXT PRIMARY KEY, pubkey_hex TEXT NOT NULL,
  post_count INTEGER NOT NULL DEFAULT 0, head_sha256 TEXT NOT NULL DEFAULT '{"0" * 64}');
CREATE TABLE posts (seq INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL,
  created_at TEXT NOT NULL, event_ts REAL NOT NULL, agent_id TEXT NOT NULL,
  vm_id TEXT NOT NULL, cohort_id TEXT NOT NULL, node_id TEXT NOT NULL,
  role TEXT NOT NULL, board_scope TEXT NOT NULL, channel TEXT NOT NULL,
  tags_json TEXT NOT NULL, body TEXT NOT NULL, body_norm_sha256 TEXT NOT NULL,
  prev_post_sha256 TEXT NOT NULL, pinned INTEGER NOT NULL DEFAULT 0,
  sig_hex TEXT NOT NULL, pubkey_hex TEXT NOT NULL);
CREATE TABLE post_tags (seq INTEGER NOT NULL, tag TEXT NOT NULL, PRIMARY KEY (seq, tag));
"""


def _clip(text: str, limit: int) -> str:
    return text[:limit]


def _fleet(
    path: Path,
    run: str,
    key: Ed25519KeyPair,
    *,
    cohort: str = "alpha",
    scope: BoardScope = "shared",
    cross_run: bool = False,
    read_limit: int = 12,
) -> FleetBoard:
    config = FleetBoardConfig(
        db_path=path,
        keypair=key,
        cohort_id=cohort,
        board_scope=scope,
        cross_run=cross_run,
        read_limit=read_limit,
    )
    return FleetBoard(config, run, _clip)


def _episode(board: FleetBoard, slot: int = 0) -> BoardEpisode:
    name = f"{board.run_id}-{slot}"
    return board.open_episode(
        lease_id=name, agent_id=name, vm_id=name, node_id="node", slot_index=slot
    )


def _one_episode_run(
    path: Path, run: str, key: Ed25519KeyPair, body: str, **config: Any
) -> tuple[BoardPost, BoardPost]:
    """One short-lived process: an agent finding plus a coordinator dead end."""
    board = _fleet(path, run, key, **config)
    try:
        episode = _episode(board)
        finding = board.store.post_message(
            episode.token, f"{body} finding", channel="findings", tags=("finding",)
        )
        failure = board.store.post_coordinator_note(
            f"{body} dead end",
            channel="dead-ends",
            tags=("failure",),
            cohort_id=episode.cohort_id,
            board_scope=config.get("scope", "shared"),
        )
        board.close_episode(episode)
    finally:
        board.close()
    return finding, failure


def _sql(path: Path, statement: str, params: tuple[object, ...] = ()) -> None:
    conn = sqlite3.connect(path)
    try:
        with conn:
            assert conn.execute(statement, params).rowcount == 1
    finally:
        conn.close()


@pytest.mark.parametrize("scope", ["shared", "cohort_only"])
def test_cross_run_reads_earlier_cohort_posts_only_when_enabled(
    tmp_path: Path, scope: BoardScope
) -> None:
    path, key = tmp_path / "board.db", generate_keypair()
    first = _one_episode_run(path, "run-1", key, "one", scope=scope)
    second = _one_episode_run(path, "run-2", key, "two", scope=scope)

    board = _fleet(path, "run-3", key, scope=scope)
    try:
        episode = _episode(board)
        assert board.read_notes(episode) == ()
        assert board.read_notes_since(episode) == ()
        assert board.store.read_posts(episode.token) == ()
        board.close_episode(episode)
    finally:
        board.close()

    board = _fleet(path, "run-4", key, scope=scope, cross_run=True)
    try:
        episode = _episode(board)
        assert board.read_notes(episode) == (*first, *second)
        assert board.read_notes_since(episode, kind="failure") == (first[1], second[1])
        assert board.read_notes_since(episode, after_seq=first[1].seq) == second
        own = board.store.post_message(episode.token, "own", channel="findings")
        pin = board.store.post_milestone("current milestone")
        page = board.read_notes(episode)
        assert page == (*first, *second, own, pin)
        assert "one dead end" in board.notes_text(page)
        # The default store read of the same slot stays inside its run.
        assert board.store.read_posts(episode.token) == (own, pin)
    finally:
        board.close()


def test_cross_run_excludes_other_cohorts_scopes_keys_and_milestones(tmp_path: Path) -> None:
    path, key = tmp_path / "board.db", generate_keypair()
    kept = _one_episode_run(path, "run-kept", key, "kept")
    _one_episode_run(path, "run-beta", key, "beta", cohort="beta")
    _one_episode_run(path, "run-private", key, "private", scope="cohort_only")
    _one_episode_run(path, "run-isolated", key, "isolated", scope="isolated")
    _one_episode_run(path, "run-foreign", generate_keypair(), "foreign")
    board = _fleet(path, "run-pin", key)
    try:
        board.store.post_milestone("old milestone")
    finally:
        board.close()

    board = _fleet(path, "run-new", key, cross_run=True, read_limit=100)
    try:
        episode = _episode(board)
        assert board.read_notes(episode) == kept
        assert board.read_notes_since(episode) == kept
    finally:
        board.close()


def test_cross_run_isolated_reader_gets_nothing(tmp_path: Path) -> None:
    path, key = tmp_path / "board.db", generate_keypair()
    for scope in ("shared", "cohort_only", "isolated"):
        _one_episode_run(path, f"run-{scope.replace('_', '-')}", key, scope, scope=scope)
    board = _fleet(path, "run-control", key, scope="isolated", cross_run=True)
    try:
        episode = _episode(board)
        board.store.post_message(episode.token, "own note")
        assert board.read_notes(episode) == ()
        assert board.read_notes_since(episode) == ()
        assert board.store.read_posts(episode.token, cross_run=True, cohort_id="alpha") == ()
    finally:
        board.close()


@pytest.mark.parametrize(
    ("source", "assignment"),
    [
        ({"cohort": "beta"}, "cohort_id='alpha'"),
        ({"scope": "isolated"}, "board_scope='shared'"),
        ({}, "body='forged'"),
        ({}, "run_id='run-other'"),
    ],
)
def test_cross_run_tampered_row_fails_closed(
    tmp_path: Path, source: dict[str, Any], assignment: str
) -> None:
    path, key = tmp_path / "board.db", generate_keypair()
    finding, _ = _one_episode_run(path, "run-old", key, "old", **source)
    _sql(path, f"UPDATE posts SET {assignment} WHERE seq=?", (finding.seq,))
    board = _fleet(path, "run-new", key, cross_run=True)
    try:
        episode = _episode(board)
        with pytest.raises(BoardIntegrityError):
            board.read_notes(episode)
        with pytest.raises(BoardIntegrityError):
            board.read_notes_since(episode)
    finally:
        board.close()


@pytest.mark.parametrize("tags_json", ["{}", "not-json", "[1]", '["finding",null]'])
def test_cross_run_malformed_tags_never_shorten_a_page(tmp_path: Path, tags_json: str) -> None:
    path, key = tmp_path / "board.db", generate_keypair()
    finding, failure = _one_episode_run(path, "run-old", key, "old")
    _sql(path, "UPDATE posts SET tags_json=? WHERE seq=?", (tags_json, finding.seq))
    board = _fleet(path, "run-new", key, cross_run=True)
    try:
        episode = _episode(board)
        own = board.store.post_message(episode.token, "own", channel="findings")
        # The malformed row fills the one-row page, so skipping it would look like the end.
        with pytest.raises(BoardIntegrityError):
            board.store.read_posts(
                episode.token, since_seq=0, limit=1, cross_run=True, cohort_id="alpha"
            )
        with pytest.raises(BoardIntegrityError):
            board.read_notes_since(episode, limit=1)
        with pytest.raises(BoardIntegrityError):
            board.read_notes(episode)
        # Pages that do not select the malformed row still read normally.
        assert board.read_notes_since(episode, finding.seq, limit=1) == (failure,)
        assert board.read_notes_since(episode, failure.seq, limit=1) == (own,)
    finally:
        board.close()


@pytest.mark.parametrize("assignment", ["body='forged'", "tags_json='{}'"])
def test_cross_run_tampering_in_one_cohort_leaves_others_readable(
    tmp_path: Path, assignment: str
) -> None:
    path, key = tmp_path / "board.db", generate_keypair()
    kept = _one_episode_run(path, "run-alpha", key, "alpha")
    tampered, _ = _one_episode_run(path, "run-beta", key, "beta", cohort="beta")
    _sql(path, f"UPDATE posts SET {assignment} WHERE seq=?", (tampered.seq,))
    board = _fleet(path, "run-alpha-new", key, cross_run=True)
    try:
        episode = _episode(board)
        assert board.read_notes(episode) == kept
        assert board.read_notes_since(episode) == kept
        board.close_episode(episode)
    finally:
        board.close()
    board = _fleet(path, "run-beta-new", key, cohort="beta", cross_run=True)
    try:
        episode = _episode(board)
        with pytest.raises(BoardIntegrityError):
            board.read_notes(episode)
    finally:
        board.close()


def test_cross_run_foreign_post_cannot_claim_the_trusted_key(tmp_path: Path) -> None:
    path, key = tmp_path / "board.db", generate_keypair()
    finding, _ = _one_episode_run(path, "run-foreign", generate_keypair(), "foreign")
    _sql(path, "UPDATE posts SET pubkey_hex=? WHERE seq=?", (key.public_key_hex, finding.seq))
    board = _fleet(path, "run-new", key, cross_run=True)
    try:
        episode = _episode(board)
        with pytest.raises(BoardIntegrityError):
            board.read_notes(episode)
    finally:
        board.close()


def test_cross_run_request_is_bound_to_the_slot_cohort(tmp_path: Path) -> None:
    path, key = tmp_path / "board.db", generate_keypair()
    _one_episode_run(path, "run-beta", key, "beta", cohort="beta")
    board = _fleet(path, "run-new", key)
    try:
        token = _episode(board).token
        with pytest.raises(BoardAuthError):
            board.store.read_posts(token, cross_run=True, cohort_id="beta")
        for blank in (None, "", "  "):
            with pytest.raises(BoardValidationError):
                board.store.read_posts(token, cross_run=True, cohort_id=blank)
        with pytest.raises(BoardValidationError):
            board.store.read_posts(token, cohort_id="alpha")
        with pytest.raises(BoardAuthError):
            board.store.read_posts("unknown", cross_run=True, cohort_id="alpha")
    finally:
        board.close()
    with (
        BoardStore(path, run_id="run-ops", keypair=key, spectator_token="ops") as store,
        pytest.raises(BoardAuthError),
    ):
        store.read_posts("ops", cross_run=True, cohort_id="beta")


def test_cross_run_adapter_rechecks_store_pages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path, key = tmp_path / "board.db", generate_keypair()
    good = _one_episode_run(path, "run-good", key, "good")
    beta = _one_episode_run(path, "run-beta", key, "beta", cohort="beta")
    private = _one_episode_run(path, "run-private", key, "private", scope="cohort_only")
    foreign = _one_episode_run(path, "run-foreign", generate_keypair(), "foreign")
    assert verify_cross_run_page(good, key.public_key_hex, run_id="run-new", cohort_id="alpha")
    board = _fleet(path, "run-new", key, cross_run=True)
    try:
        episode = _episode(board)
        for page in (beta, private, foreign, good[::-1], (good[0], good[0])):

            def substitute(
                *_args: object, _page: tuple[BoardPost, ...] = page, **_kwargs: object
            ) -> tuple[BoardPost, ...]:
                return _page

            monkeypatch.setattr(board.store, "read_posts", substitute)
            with pytest.raises(BoardIntegrityError):
                board.read_notes(episode)
    finally:
        board.close()


def test_cross_run_pages_are_bounded_ordered_and_leave_live_slots_valid(tmp_path: Path) -> None:
    path, key = tmp_path / "board.db", generate_keypair()
    live = _fleet(path, "run-live", key, cross_run=True, read_limit=5)
    try:
        episode = _episode(live)
        posts: list[BoardPost] = []
        # A second run's BoardStore opens and posts while the first run's slot is live.
        # (Opening an unscoped CoordinatorStateStore still retires every lease in the database.)
        with BoardStore(path, run_id="run-peer", keypair=key) as peer:
            for index in range(6):
                posts.append(live.store.post_message(episode.token, f"live {index}"))
                posts.append(
                    peer.post_coordinator_note(
                        f"peer {index}", channel="dead-ends", tags=("failure",), cohort_id="alpha"
                    )
                )
            assert live.store.resolve_slot(episode.token) is not None
            assert live.read_notes(episode) == tuple(posts[-5:])
            assert live.read_notes(episode) == live.read_notes(episode)
            paged: list[BoardPost] = []
            while page := live.read_notes_since(episode, paged[-1].seq if paged else 0):
                assert len(page) <= 5
                paged.extend(page)
            assert paged == posts
            text = live.notes_text(live.read_notes(episode))
            assert [line.split("] ")[1] for line in text.splitlines()] == [
                post.body for post in posts[-5:]
            ]
        # Per-run hash chains are unaffected by cross-run reads.
        history = tuple(post for post in posts if post.run_id == "run-live")
        assert verify_chain(history, key.public_key_hex, live.store.checkpoint())
    finally:
        live.close()


def test_cross_run_reads_existing_database_without_migration(tmp_path: Path) -> None:
    """Posts signed before this feature verify as is: the cohort was always signed."""
    path, key = tmp_path / "board.db", generate_keypair()
    payload: dict[str, object] = {
        "seq": 1,
        "prev_post_sha256": "0" * 64,
        "run_id": "run-old",
        "created_at": "2026-12-24T00:00:00Z",
        "agent_id": "agent-old",
        "vm_id": "vm-old",
        "cohort_id": "alpha",
        "node_id": "node",
        "role": "researcher",
        "board_scope": "shared",
        "channel": "findings",
        "tags": ["finding"],
        "body": "old finding",
        "pinned": False,
    }
    message = json.dumps(
        {**payload, "domain": "swarmlab:board-post:v2"}, sort_keys=True, separators=(",", ":")
    ).encode()
    signature = key.sign(message).hex()
    row = {name: value for name, value in payload.items() if name != "tags"} | {
        "tags_json": '["finding"]',
        "event_ts": 1.0,
        "body_norm_sha256": hashlib.sha256(b"old finding").hexdigest(),
        "sig_hex": signature,
        "pubkey_hex": key.public_key_hex,
    }

    def columns(conn: sqlite3.Connection) -> list[tuple[object, ...]]:
        return conn.execute("PRAGMA table_info(posts)").fetchall()

    conn = sqlite3.connect(path)
    try:
        conn.executescript(_EXISTING_SCHEMA)
        with conn:
            conn.execute(
                f"INSERT INTO posts ({','.join(row)}) VALUES ({','.join('?' * len(row))})",
                tuple(row.values()),
            )
            conn.execute("INSERT INTO post_tags VALUES (1, 'finding')")
        before = columns(conn)
        board = _fleet(path, "run-new", key, cross_run=True)
        try:
            episode = _episode(board)
            (post,) = board.read_notes(episode)
            assert (post.run_id, post.body, post.sig_hex) == ("run-old", "old finding", signature)
            assert board.read_notes_since(episode, kind="finding") == (post,)
            assert board.store.read_posts(episode.token) == ()
        finally:
            board.close()
        assert columns(conn) == before
    finally:
        conn.close()


@pytest.mark.parametrize(
    ("scope", "cross_run"),
    [("isolated", False), ("shared", False), ("shared", True)],
)
def test_concurrent_peer_fleet_boards_isolate_active_leases(
    tmp_path: Path, scope: BoardScope, cross_run: bool
) -> None:
    path, key = tmp_path / "shared-peers.db", generate_keypair()
    board_a = _fleet(path, "run-a", key, scope=scope, cross_run=cross_run)
    board_b: FleetBoard | None = None
    try:
        ep_a = board_a.open_episode(
            lease_id="run-a-0",
            agent_id="run-a-0",
            vm_id="run-a-0",
            node_id="node-0",
            slot_index=0,
        )
        first_a = board_a.store.post_message(ep_a.token, "run-a before peer")

        # Peer run shares the exact same (node-0, slot 0) while run-a is live.
        board_b = _fleet(path, "run-b", key, scope=scope, cross_run=cross_run)
        ep_b = board_b.open_episode(
            lease_id="run-b-0",
            agent_id="run-b-0",
            vm_id="run-b-0",
            node_id="node-0",
            slot_index=0,
        )

        # Opening run-b on the same slot must not retire or collide with run-a's lease.
        assert board_a.store.resolve_slot(ep_a.token) is not None
        assert board_b.store.resolve_slot(ep_b.token) is not None

        # Same-run duplicate acquire on (run-a, node-0, slot 0) still fails closed.
        with pytest.raises(ValueError, match="slot lease conflict"):
            board_a.open_episode(
                lease_id="run-a-dup",
                agent_id="run-a-dup",
                vm_id="run-a-dup",
                node_id="node-0",
                slot_index=0,
            )

        second_a = board_a.store.post_message(ep_a.token, "run-a after peer")
        first_b = board_b.store.post_message(ep_b.token, "run-b concurrent")

        assert board_a.store.read_posts(ep_a.token) == (first_a, second_a)
        assert board_b.store.read_posts(ep_b.token) == (first_b,)
        if cross_run:
            assert board_a.read_notes(ep_a) == (first_a, second_a, first_b)
            assert board_b.read_notes(ep_b) == (first_a, second_a, first_b)
        else:
            assert board_a.read_notes(ep_a) == (first_a, second_a)
            assert board_b.read_notes(ep_b) == (first_b,)
    finally:
        if board_b is not None:
            board_b.close()
        board_a.close()


def test_crashed_run_leftover_same_slot_lease_does_not_block_fresh_run(tmp_path: Path) -> None:
    path, key = tmp_path / "crashed-leftover.db", generate_keypair()
    board_old = _fleet(path, "run-old", key, scope="shared", cross_run=True)
    try:
        ep_old = board_old.open_episode(
            lease_id="run-old-0",
            agent_id="run-old-0",
            vm_id="run-old-0",
            node_id="node-0",
            slot_index=0,
        )
        old_post = board_old.store.post_message(ep_old.token, "from crashed run")
    finally:
        # Close without close_episode to simulate an unclean crash leaving an active lease.
        board_old.close()

    board_new = _fleet(path, "run-new", key, scope="shared", cross_run=True)
    try:
        ep_new = board_new.open_episode(
            lease_id="run-new-0",
            agent_id="run-new-0",
            vm_id="run-new-0",
            node_id="node-0",
            slot_index=0,
        )
        new_post = board_new.store.post_message(ep_new.token, "from fresh run")
        assert board_new.read_notes(ep_new) == (old_post, new_post)
        assert board_new.store.read_posts(ep_new.token) == (new_post,)
    finally:
        board_new.close()

    conn = sqlite3.connect(path)
    try:
        rows = dict(
            conn.execute(
                "SELECT lease_id, state FROM slot_leases WHERE lease_id IN ('run-old-0', 'run-new-0')"
            ).fetchall()
        )
    finally:
        conn.close()
    assert rows == {"run-old-0": "active", "run-new-0": "active"}


def test_board_store_isolates_identical_agent_id_across_runs_on_same_slot(tmp_path: Path) -> None:
    path, key = tmp_path / "same-agent-peers.db", generate_keypair()
    board_a = _fleet(path, "run-a", key, scope="shared", cross_run=True)
    board_b = _fleet(path, "run-b", key, scope="shared", cross_run=True)
    try:
        ep_a = board_a.open_episode(
            lease_id="lease-run-a",
            agent_id="agent-slot-0",
            vm_id="vm-slot-0",
            node_id="node-0",
            slot_index=0,
        )
        ep_b = board_b.open_episode(
            lease_id="lease-run-b",
            agent_id="agent-slot-0",
            vm_id="vm-slot-0",
            node_id="node-0",
            slot_index=0,
        )
        post_a = board_a.store.post_message(ep_a.token, "run-a same agent")
        post_b = board_b.store.post_message(ep_b.token, "run-b same agent")
        assert board_a.read_notes(ep_a) == (post_a, post_b)
        assert board_b.read_notes(ep_b) == (post_a, post_b)

        board_a.close_episode(ep_a)
        assert board_a.store.resolve_slot(ep_a.token) is None
        assert board_b.store.resolve_slot(ep_b.token) is not None
        post_b2 = board_b.store.post_message(ep_b.token, "run-b after run-a close")
        assert board_b.store.read_posts(ep_b.token) == (post_b, post_b2)
    finally:
        board_b.close()
        board_a.close()


def test_same_run_restart_fences_only_matching_run_leases(tmp_path: Path) -> None:
    path, key = tmp_path / "restart-isolation.db", generate_keypair()
    board_a = _fleet(path, "run-a", key, scope="shared", cross_run=True)
    board_b = _fleet(path, "run-b", key, scope="shared", cross_run=True)
    restarted_a: FleetBoard | None = None
    try:
        ep_a = _episode(board_a, slot=0)
        ep_b = _episode(board_b, slot=0)
        post_a = board_a.store.post_message(ep_a.token, "run-a gen1")
        post_b1 = board_b.store.post_message(ep_b.token, "run-b gen1")

        # Re-opening run-a retires run-a's prior active lease without touching run-b on slot 0.
        restarted_a = _fleet(path, "run-a", key, scope="shared", cross_run=True)
        assert board_a.store.resolve_slot(ep_a.token) is None
        with pytest.raises(BoardAuthError):
            board_a.store.post_message(ep_a.token, "stale run-a write")
        with pytest.raises(BoardAuthError):
            board_a.store.read_posts(ep_a.token)

        assert board_b.store.resolve_slot(ep_b.token) is not None
        post_b2 = board_b.store.post_message(ep_b.token, "run-b after run-a restart")
        assert board_b.read_notes(ep_b) == (post_a, post_b1, post_b2)

        # Direct run-scoped CoordinatorStateStore also fences only its own run and stays isolated.
        ep_a2 = restarted_a.open_episode(
            lease_id="run-a-gen2",
            agent_id="run-a-gen2",
            vm_id="run-a-gen2",
            node_id="node",
            slot_index=0,
        )
        assert restarted_a.store.resolve_slot(ep_a2.token) is not None
        with CoordinatorStateStore(path, run_id="run-a") as scoped_a:
            assert scoped_a.run_id == "run-a"
            assert scoped_a.active_leases("run-a") == ()
            assert restarted_a.store.resolve_slot(ep_a2.token) is None
            assert not scoped_a.release_lease(ep_b.lease_id)
            with pytest.raises(ValueError, match="scoped to run_id"):
                scoped_a.active_leases("run-b")
            with pytest.raises(ValueError, match="scoped to run_id"):
                scoped_a.register_placements([_shard("run-b", "node", "alpha", 0, 2)])
            with pytest.raises(ValueError, match="scoped to run_id"):
                _lease(scoped_a, "run-b", "foreign", "a", "vm", "alpha", "node", 2)
            with pytest.raises(ValueError, match="scoped to run_id"):
                scoped_a.record_shard_spend("run-b", "node", "alpha", 1.0)
            with pytest.raises(ValueError, match="scoped to run_id"):
                scoped_a.get_shard_budget("run-b", "node", "alpha")

        assert board_b.store.resolve_slot(ep_b.token) is not None
        post_b3 = board_b.store.post_message(ep_b.token, "run-b still active")
        assert board_b.store.read_posts(ep_b.token) == (post_b1, post_b2, post_b3)
    finally:
        if restarted_a is not None:
            restarted_a.close()
        board_b.close()
        board_a.close()


def test_unscoped_coordinator_store_retires_active_leases_across_runs(tmp_path: Path) -> None:
    path, key = tmp_path / "unscoped-retire.db", generate_keypair()
    board_a = _fleet(path, "run-a", key, scope="shared")
    board_b = _fleet(path, "run-b", key, scope="shared")
    try:
        ep_a = _episode(board_a, slot=0)
        ep_b = _episode(board_b, slot=0)
        assert board_a.store.resolve_slot(ep_a.token) is not None
        assert board_b.store.resolve_slot(ep_b.token) is not None

        with CoordinatorStateStore(path) as unscoped:
            assert unscoped.run_id is None
            assert unscoped.active_leases("run-a") == ()
            assert unscoped.active_leases("run-b") == ()

        for board, ep in ((board_a, ep_a), (board_b, ep_b)):
            assert board.store.resolve_slot(ep.token) is None
            with pytest.raises(BoardAuthError):
                board.store.post_message(ep.token, "denied after unscoped open")
            with pytest.raises(BoardAuthError):
                board.store.read_posts(ep.token)
    finally:
        board_b.close()
        board_a.close()


def test_legacy_db_global_slot_index_migrates_to_per_run_scope(tmp_path: Path) -> None:
    path = tmp_path / "legacy-coord.db"
    conn = sqlite3.connect(path)
    try:
        with conn:
            conn.executescript(
                """
                CREATE TABLE shards (
                    run_id TEXT NOT NULL,
                    node_id TEXT NOT NULL,
                    cohort_id TEXT NOT NULL,
                    slot_start INTEGER NOT NULL,
                    slot_count INTEGER NOT NULL,
                    budget_cap_micros INTEGER NOT NULL,
                    spent_micros INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'active',
                    PRIMARY KEY (run_id, node_id, cohort_id)
                );
                CREATE TABLE slot_leases (
                    lease_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    node_id TEXT NOT NULL,
                    slot_index INTEGER NOT NULL,
                    cohort_id TEXT NOT NULL,
                    agent_id TEXT NOT NULL,
                    vm_id TEXT NOT NULL,
                    state TEXT NOT NULL,
                    acquired_at REAL NOT NULL,
                    expires_at REAL NOT NULL
                );
                CREATE UNIQUE INDEX idx_leases_active_physical
                    ON slot_leases(node_id, slot_index) WHERE state = 'active';
                CREATE INDEX idx_leases_run_state ON slot_leases(run_id, state);
                """
            )
            conn.execute(
                "INSERT INTO shards (run_id, node_id, cohort_id, slot_start, slot_count, "
                "budget_cap_micros, spent_micros, status) "
                "VALUES ('run-old', 'node-0', 'alpha', 0, 1, 10, 0, 'active')"
            )
            conn.execute(
                "INSERT INTO slot_leases (lease_id, run_id, node_id, slot_index, cohort_id, "
                "agent_id, vm_id, state, acquired_at, expires_at) "
                "VALUES ('lease-old', 'run-old', 'node-0', 0, 'alpha', "
                "'agent-old', 'vm-old', 'active', 100.0, 1000.0)"
            )
        # Confirm legacy index blocks a second run on (node-0, slot 0) before migration.
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO slot_leases (lease_id, run_id, node_id, slot_index, cohort_id, "
                "agent_id, vm_id, state, acquired_at, expires_at) "
                "VALUES ('lease-pre', 'run-new', 'node-0', 0, 'alpha', "
                "'agent-new', 'vm-new', 'active', 100.0, 1000.0)"
            )
    finally:
        conn.close()

    with CoordinatorStateStore(path, run_id="run-new", clock=lambda: 100.0) as coord:
        coord.register_placements([_shard("run-new", "node-0", "alpha", 0, 1)])
        _lease(coord, "run-new", "lease-new", "agent-new", "vm-new", "alpha", "node-0", 0)
        assert len(coord.active_leases("run-new")) == 1
        # Same-run duplicate on (run-new, node-0, slot 0) still fails closed.
        with pytest.raises(ValueError, match="slot lease conflict"):
            _lease(coord, "run-new", "lease-dup", "agent-dup", "vm-dup", "alpha", "node-0", 0)

    conn = sqlite3.connect(path)
    try:
        indexes = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'index' AND tbl_name = 'slot_leases'"
            ).fetchall()
        }
        lease_columns = {
            row[1] for row in conn.execute("PRAGMA table_info(slot_leases)").fetchall()
        }
        lease_rows = {
            row[0]: (row[1], row[2])
            for row in conn.execute("SELECT lease_id, state, exclusive FROM slot_leases").fetchall()
        }
    finally:
        conn.close()
    assert "idx_leases_active_physical" not in indexes
    assert "idx_leases_active_run_slot" in indexes
    assert "exclusive" in lease_columns
    assert lease_rows == {"lease-old": ("active", 0), "lease-new": ("active", 0)}


def test_unscoped_coordinator_store_enforces_global_slot_exclusivity(tmp_path: Path) -> None:
    now = [100.0]
    path = tmp_path / "unscoped-exclusive.db"
    with CoordinatorStateStore(path, clock=lambda: now[0]) as coord:
        assert coord.run_id is None
        coord.register_placements(
            [
                _shard("run-a", "node-0", "alpha", 0, 1),
                _shard("run-b", "node-0", "alpha", 0, 1),
            ]
        )
        _lease(coord, "run-a", "lease-a1", "agent-a1", "vm-a1", "alpha", "node-0", 0, expiry=200.0)
        with pytest.raises(ValueError, match="slot lease conflict"):
            _lease(
                coord, "run-b", "lease-b1", "agent-b1", "vm-b1", "alpha", "node-0", 0, expiry=250.0
            )

        # Once run-a's lease expires, the unscoped store reclaims the slot globally for run-b.
        now[0] = 200.0
        _lease(coord, "run-b", "lease-b2", "agent-b2", "vm-b2", "alpha", "node-0", 0, expiry=300.0)
        assert coord.active_leases("run-a") == ()
        assert len(coord.active_leases("run-b")) == 1

        with pytest.raises(ValueError, match="slot lease conflict"):
            _lease(
                coord, "run-a", "lease-a2", "agent-a2", "vm-a2", "alpha", "node-0", 0, expiry=350.0
            )
        assert coord.release_lease("lease-b2") is True
        _lease(coord, "run-a", "lease-a3", "agent-a3", "vm-a3", "alpha", "node-0", 0, expiry=350.0)
        assert len(coord.active_leases("run-a")) == 1

    conn = sqlite3.connect(path)
    try:
        expired_state = conn.execute(
            "SELECT state FROM slot_leases WHERE lease_id = 'lease-a1'"
        ).fetchone()
    finally:
        conn.close()
    assert expired_state == ("expired",)


def test_mixed_ownership_slot_exclusivity_is_symmetric(tmp_path: Path) -> None:
    now = [100.0]
    path = tmp_path / "mixed-exclusive.db"
    with (
        CoordinatorStateStore(path, clock=lambda: now[0]) as unscoped,
        CoordinatorStateStore(path, run_id="run-b", clock=lambda: now[0]) as scoped,
    ):
        unscoped.register_placements([_shard("run-a", "node-0", "alpha", 0, 2)])
        scoped.register_placements([_shard("run-b", "node-0", "alpha", 0, 2)])

        # Direction A (release): unscoped exclusive lease blocks scoped on the same slot,
        # while a different slot remains available, until released.
        _lease(
            unscoped, "run-a", "lease-a1", "agent-a1", "vm-a1", "alpha", "node-0", 0, expiry=200.0
        )
        with pytest.raises(ValueError, match="slot lease conflict"):
            _lease(
                scoped, "run-b", "lease-b1", "agent-b1", "vm-b1", "alpha", "node-0", 0, expiry=200.0
            )
        _lease(
            scoped,
            "run-b",
            "lease-b-slot1",
            "agent-b-slot1",
            "vm-b-slot1",
            "alpha",
            "node-0",
            1,
            expiry=200.0,
        )
        assert unscoped.release_lease("lease-a1") is True
        _lease(scoped, "run-b", "lease-b2", "agent-b2", "vm-b2", "alpha", "node-0", 0, expiry=200.0)

        # Direction B (release): active scoped lease blocks unscoped on the same slot until
        # released.
        with pytest.raises(ValueError, match="slot lease conflict"):
            _lease(
                unscoped,
                "run-a",
                "lease-a2",
                "agent-a2",
                "vm-a2",
                "alpha",
                "node-0",
                0,
                expiry=250.0,
            )
        assert scoped.release_lease("lease-b2") is True

        # Direction A (expiry): unscoped exclusive lease blocks scoped until it expires, then
        # scoped reclaims the expired exclusive lease and acquires the slot.
        _lease(
            unscoped, "run-a", "lease-a3", "agent-a3", "vm-a3", "alpha", "node-0", 0, expiry=250.0
        )
        with pytest.raises(ValueError, match="slot lease conflict"):
            _lease(
                scoped, "run-b", "lease-b3", "agent-b3", "vm-b3", "alpha", "node-0", 0, expiry=300.0
            )
        now[0] = 250.0
        _lease(scoped, "run-b", "lease-b4", "agent-b4", "vm-b4", "alpha", "node-0", 0, expiry=350.0)
        assert unscoped.active_leases("run-a") == ()
        assert len(scoped.active_leases("run-b")) == 1

        # Direction B (expiry): active scoped lease blocks unscoped until it expires, then
        # unscoped reclaims it globally and acquires the slot.
        with pytest.raises(ValueError, match="slot lease conflict"):
            _lease(
                unscoped,
                "run-a",
                "lease-a4",
                "agent-a4",
                "vm-a4",
                "alpha",
                "node-0",
                0,
                expiry=400.0,
            )
        now[0] = 350.0
        _lease(
            unscoped, "run-a", "lease-a5", "agent-a5", "vm-a5", "alpha", "node-0", 0, expiry=450.0
        )
        assert scoped.active_leases("run-b") == ()
        assert len(unscoped.active_leases("run-a")) == 1

    conn = sqlite3.connect(path)
    try:
        rows = {
            row[0]: (row[1], row[2])
            for row in conn.execute(
                "SELECT lease_id, state, exclusive FROM slot_leases "
                "WHERE lease_id IN ('lease-a3', 'lease-b4', 'lease-a5')"
            ).fetchall()
        }
    finally:
        conn.close()
    assert rows == {
        "lease-a3": ("expired", 1),
        "lease-b4": ("expired", 0),
        "lease-a5": ("active", 1),
    }


def _make_fleet_problem(tmp_path: Path) -> ProblemSpec:
    repo = tmp_path / "mirror" / "toy"
    repo.mkdir(parents=True)
    _git(repo, "init", "-q", "-b", "main")
    (repo / "value.txt").write_text("1\n")
    (repo / "check.py").write_text(CHECK_PY)
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "seed")
    sha = _git(repo, "rev-parse", "HEAD").strip()
    return ProblemSpec(
        problem_id="toy-score",
        title="toy",
        description="maximize value.txt",
        repo_url=str(repo),
        base_sha=sha,
        allowed_paths=("value.txt",),
        frozen_paths=("check.py",),
        verifier=VerifierSpec(
            command=("python3", "check.py"),
            timeout_seconds=30,
            metric_key="score",
            direction=MetricDirection.MAXIMIZE,
        ),
        baseline_metric=1.0,
    )


@pytest.mark.parametrize("mode", ["crashed_leftover", "live_peer"])
def test_fleet_runner_e2e_survives_crashed_and_live_peer_same_slot_leases(
    tmp_path: Path, mode: str
) -> None:
    problem = _make_fleet_problem(tmp_path)
    key = generate_keypair()
    board_cfg = FleetBoardConfig(
        db_path=tmp_path / "board.sqlite3",
        keypair=key,
        board_scope="shared",
    )
    nodes: list[FakeWorker] = []
    held_board: FleetBoard | None = None
    held_episodes: list[BoardEpisode] = []
    try:
        for i in (1, 2):
            root = tmp_path / f"node{i}"
            root.mkdir()
            nodes.append(FakeWorker(node=f"robot-swarm-{i}", root=root).start())

        prior_run_id = "fleet-old" if mode == "crashed_leftover" else "fleet-peer"
        held_board = FleetBoard(board_cfg, prior_run_id, sanitize_untrusted_hint)
        for i in range(len(nodes)):
            name = f"{prior_run_id}-{i}"
            held_episodes.append(
                held_board.open_episode(
                    lease_id=name,
                    agent_id=name,
                    vm_id=name,
                    node_id=f"robot-swarm-{i + 1}",
                    slot_index=0,
                )
            )
        if mode == "crashed_leftover":
            # Close DB handles without releasing leases to emulate an unclean crash.
            held_board.close()
            held_board = None

        runner = FleetRunner(
            FleetConfig(
                tasks=(FleetTask(problem, RepoSource.from_problem(problem)),),
                worker_urls=tuple(w.url for w in nodes),
                llm_factory=lambda _i: NoteChat(4, []),
                ledger_root=tmp_path / "ledger",
                concurrency=1,
                episodes=1,
                max_budget_usd=1.0,
                worker_token=WORKER_TOKEN,
                board=board_cfg,
                run_id="fleet-new",
            )
        )
        summary = runner.run()
        assert summary.episodes_finished == 1
        assert summary.stop_reason == "episodes complete"

        if mode == "live_peer":
            assert held_board is not None
            for idx, ep in enumerate(held_episodes):
                assert held_board.store.resolve_slot(ep.token) is not None
                posted = held_board.store.post_message(ep.token, f"peer alive {idx}")
                assert posted in held_board.store.read_posts(ep.token)
        else:
            conn = sqlite3.connect(board_cfg.db_path)
            try:
                states = dict(
                    conn.execute(
                        "SELECT lease_id, state FROM slot_leases WHERE run_id = ?",
                        (prior_run_id,),
                    ).fetchall()
                )
            finally:
                conn.close()
            assert states == {f"{prior_run_id}-0": "active", f"{prior_run_id}-1": "active"}
    finally:
        if held_board is not None:
            held_board.close()
        for node in nodes:
            node.stop()


@pytest.mark.parametrize("bad_run_id", ["", "   ", " run-a", "run-a ", "a" * 65, "\ud800"])
def test_coordinator_store_rejects_invalid_run_id(tmp_path: Path, bad_run_id: str) -> None:
    db_path = tmp_path / "invalid-run-id.db"
    with pytest.raises(ValueError, match="run_id"):
        CoordinatorStateStore(db_path, run_id=bad_run_id)
    assert not db_path.exists()
