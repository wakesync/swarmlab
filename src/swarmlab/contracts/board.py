"""Shared board failure and read-lineage contracts for the harness and coordinator."""

from collections.abc import Sequence


class BoardError(ValueError):
    """Base error for signed message board operations."""


class BoardAuthError(BoardError):
    """Raised when a board slot token or spectator token is missing or invalid."""


class RunnerReplacedError(BoardAuthError):
    """A newer runner took over this run. The handle can never write again."""


class BoardRateLimitError(BoardError):
    """Raised when an agent posts faster than the configured rate limit."""


class BoardValidationError(BoardError):
    """Raised when a post body, channel, tag, or read bound is invalid."""


class BoardIntegrityError(BoardError):
    """Raised when a stored post fails Ed25519 verification against the run pubkey."""


def board_read_event(
    *,
    post_seqs: Sequence[int],
    post_hashes: Sequence[str],
    after_seq: int,
    kind_filter: str,
    count: int,
    source: str = "tool",
    problem_id: str | None = None,
    turn: int | None = None,
) -> dict[str, object]:
    """Typed payload for a ``board.read`` causal-lineage telemetry event."""
    payload: dict[str, object] = {
        "post_seqs": [int(s) for s in post_seqs],
        "post_hashes": [str(h) for h in post_hashes],
        "after_seq": int(after_seq),
        "kind_filter": str(kind_filter),
        "count": int(count),
        "source": str(source),
    }
    if problem_id is not None:
        payload["problem_id"] = problem_id
    if turn is not None:
        payload["turn"] = int(turn)
    return payload
