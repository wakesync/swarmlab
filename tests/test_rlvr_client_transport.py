"""Malformed HTTP responses must not escape the rollout adapter or undo a score."""

import io
import json
from email.message import Message
from http.client import BadStatusLine, IncompleteRead, InvalidURL
from typing import cast
from urllib.error import HTTPError
from urllib.request import Request

import pytest

from swarmlab.rlvr import (
    RLVREnvClient,
    RLVREnvError,
    SpotGPUGRPOBridge,
    TokenizedTurn,
    verifiers_rollout_adapter,
)


class BrokenBody(io.BytesIO):
    def read(self, size: int | None = -1) -> bytes:
        raise IncompleteRead(b"partial")


@pytest.mark.parametrize("call", ["reset", "step", "score", "close"])
@pytest.mark.parametrize("cut", ["status", "body", "error_body"])
def test_cut_reply(monkeypatch: pytest.MonkeyPatch, call: str, cut: str) -> None:
    client = RLVREnvClient("http://env.invalid")
    replies = {
        "reset": {"env_id": "e", "system_prompt": "s", "observation": "o"},
        "step": {"done": True},
        "score": {"env_id": "e", "trainable": True, "reward": 2, "learning_reward": 2},
        "close": {"ok": True},
    }
    seen: list[str] = []
    errors: list[HTTPError] = []

    def send(req: Request, *, timeout: float) -> io.BytesIO:
        name = "close" if req.get_method() == "DELETE" else req.selector.rsplit("/", 1)[1]
        seen.append(name)
        if name != call:
            return io.BytesIO(json.dumps(replies[name]).encode())
        if cut == "status":
            raise BadStatusLine("HTTP/")
        if cut == "error_body":
            errors.append(HTTPError(req.full_url, 502, "unavailable", Message(), BrokenBody()))
            raise errors[-1]
        return BrokenBody()

    monkeypatch.setattr(client._opener, "open", send)
    record = verifiers_rollout_adapter(client, "toy", lambda _: "ok")
    kept = call == "close"
    expected = 2 if kept else None
    assert record["reward"] == expected and record["trainable"] is kept
    info = cast(dict[str, object], record["info"])
    if kept:
        assert info == replies["score"]
    else:
        assert info["status"] == (502 if cut == "error_body" else 503)
    turn = TokenizedTurn({"content": "ok"}, (2,), (-0.1,), (1,))
    row = SpotGPUGRPOBridge(client, lambda _: turn).rollout("toy")
    assert row.reward == expected and row.trainable is kept
    assert row.stop_reason == ("scored" if kept else "infrastructure_error")
    assert seen.count(call) == 2 and seen.count("close") == (0 if call == "reset" else 2)
    if cut == "error_body":
        assert len(errors) == 2 and all(error.closed for error in errors)


def test_invalid_port_is_not_an_outage() -> None:
    client = RLVREnvClient("http://env.invalid:abc")
    with pytest.raises(InvalidURL):
        verifiers_rollout_adapter(client, "toy", lambda _: "ok")


@pytest.mark.parametrize("status", [401, 404, 422])
def test_cut_error_body_preserves_caller_error(
    monkeypatch: pytest.MonkeyPatch, status: int
) -> None:
    client = RLVREnvClient("http://env.invalid")
    body = BrokenBody()
    error = HTTPError("http://env.invalid", status, "refused", Message(), body)

    def send(req: Request, *, timeout: float) -> io.BytesIO:
        raise error

    monkeypatch.setattr(client._opener, "open", send)
    with pytest.raises(RLVREnvError) as refused:
        verifiers_rollout_adapter(client, "toy", lambda _: "ok")
    assert refused.value.status == status
    assert body.closed
