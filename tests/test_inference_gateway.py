"""Gateway replay-window and backend-generation boundaries without HTTP timing."""

import pytest

from swarmlab.cluster.turn_router import Reply, RoutingError, TurnRouter

REPLY: Reply = (
    200,
    {"Content-Type": "application/json"},
    b'{"choices":[{"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}',
    None,
)


def test_cache_eviction_never_redispatches_a_recently_evicted_identity() -> None:
    router = TurnRouter("http://127.0.0.1:1", frozenset(), max_slots=1)
    lease = router.lease()
    for index in range(4097):
        key = ("slot", "token-hash", f"{index:064x}")
        with router.claim(key, "payload") as hit:
            assert hit is None
            router.finish(lease, key, REPLY)
    oldest = ("slot", "token-hash", "0" * 64)
    for payload, status in (("payload", 410), ("different", 409)):
        with pytest.raises(RoutingError) as exc, router.claim(oldest, payload):
            pytest.fail("evicted key admitted for dispatch")
        assert exc.value.status == status
    with router.claim(("slot", "token-hash", f"{4096:064x}"), "payload") as cached:
        assert cached == REPLY


def test_old_generation_cannot_complete_after_same_backend_returns_to_ready() -> None:
    router = TurnRouter("http://127.0.0.1:1", frozenset())
    key = ("slot", "token-hash", "f" * 64)
    with router.claim(key, "payload"):
        old = router.lease()
        router.transition("default", False)
        router.transition("default", True)
        with pytest.raises(RoutingError) as exc:
            router.finish(old, key, REPLY)
        assert exc.value.status == 503
    with router.claim(key, "payload") as retry:
        assert retry is None
        router.finish(router.lease(), key, REPLY)
    with router.claim(key, "payload") as cached:
        assert cached == REPLY
