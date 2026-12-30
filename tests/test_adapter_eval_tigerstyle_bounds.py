"""TigerStyle P2-TIGER-18 regression bounds for the 5 non-frozen adapter eval modules."""

from __future__ import annotations

import ast
import json
import math
import socket
import threading
import time
from collections.abc import Iterator
from decimal import Decimal
from typing import Any, cast
from urllib.request import Request

import pytest
from pydantic import ValidationError

from swarmlab.adapters import _eval_expression as expr_mod
from swarmlab.adapters import differential as diff_mod
from swarmlab.adapters import eval_client as client_mod
from swarmlab.adapters import eval_scorecard as score_mod
from swarmlab.adapters._eval_bounded import (
    MAX_DECIMAL_COST_USD,
    MAX_JSON_DEPTH,
    MAX_JSON_INT_DIGITS,
    MAX_JSON_OBJECT_KEYS,
    MAX_LATENCY_MS,
    MAX_SEED,
    MAX_TOKEN_COUNT,
    audit_json_value,
)
from swarmlab.adapters._eval_expression import (
    MAX_ASSERTION_CHARS,
    MAX_ASSERTIONS,
    MAX_AST_DEPTH,
    MAX_AST_NODES,
    MAX_EXPRESSION_BYTES,
    MAX_INT_BITS,
    run_assertions,
    valid_assertion,
)
from swarmlab.adapters.differential import (
    MAX_ARG_BYTES,
    MAX_ARGS,
    MAX_CASE_ID_CHARS,
    MAX_COMMAND_BYTES,
    MAX_CORPUS_STDIN_BYTES,
    MAX_EXIT_CODE,
    MAX_SHRINK_CHUNKS,
    MAX_SPREAD_LIMIT,
    DifferentialCase,
    DifferentialOracle,
)
from swarmlab.adapters.eval_client import (
    MAX_DNS_ADDRS,
    MAX_FINISH_REASON_CHARS,
    MAX_RESPONSE_HEADER_BYTES,
    MAX_RESPONSE_HEADER_COUNT,
    MAX_RESPONSE_HEADER_LINE_BYTES,
    MAX_TEMPERATURE,
    MAX_TIMEOUT_S,
    MAX_WIRE_CHOICES,
    EvalClientError,
    EvalEndpointConfig,
    call_chat_completion,
    detect_refusal,
    strict_json_loads,
    unique_json_object,
)
from swarmlab.adapters.eval_scorecard import (
    EvalScorecard,
    PairedMetrics,
    build_eval_scorecard,
    render_scorecard_markdown,
)
from swarmlab.adapters.eval_suite import (
    MAX_CUSTOM_VERIFIERS,
    MAX_RUN_WALL_S,
    MAX_TASKS,
    CohortEvalResult,
    EvalSuite,
    EvalTask,
    EvalTaskOutcome,
    PairedABEvalResult,
    PairedABRunConfig,
    build_builtin_eval_suite,
    run_paired_ab,
)
from swarmlab.sandbox._oracle import Output

WIRE_OK = (
    b'{"choices":[{"finish_reason":"stop","message":{"content":"42"}}],'
    b'"usage":{"prompt_tokens":5,"completion_tokens":1,"total_tokens":6,"cost":0.01}}'
)


def _wire_with(content: str, cost: str | None = "0.01") -> bytes:
    return json.dumps(
        {
            "choices": [{"finish_reason": "stop", "message": {"content": content}}],
            "usage": {
                "prompt_tokens": 2,
                "completion_tokens": 1,
                "total_tokens": 3,
                "cost": cost,
            },
        }
    ).encode("utf-8")


def _raw_tcp_server(raw_response: bytes) -> Iterator[str]:
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    srv.listen(4)
    port = srv.getsockname()[1]
    stop = threading.Event()

    def serve() -> None:
        srv.settimeout(0.05)
        while not stop.is_set():
            try:
                conn, _ = srv.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            with conn:
                conn.settimeout(0.5)
                try:
                    conn.recv(4096)
                    conn.sendall(raw_response)
                except OSError:
                    pass

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        stop.set()
        srv.close()
        thread.join(timeout=2)


# ---------------------------------------------------------------------------
# _eval_expression
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "expression",
    [
        "9**9**9",
        "x**100",
        "1 << 1000000",
        "1000 >> 2",
        "'a' * 100000000",
        "[0] * 100000000",
        "1 // 0",
        "1 % 0",
        "True",
        "False",
        "1.5",
        "None",
        str(1 << MAX_INT_BITS),
        f"{(1 << 127)} * {(1 << 127)}",
        "x\0",
        "x + \ud800",
        "x + " + "é" * (MAX_EXPRESSION_BYTES // 2),
    ],
)
def test_expression_rejects_dos_overflow_surrogate_nul_and_byte_cap(expression: str) -> None:
    assert not run_assertions(expression, ("assert f(1) == 1",))


def test_expression_rejects_unicode_digits_and_oversize_assertions() -> None:
    assert valid_assertion("assert f(-12345678) == -1234567890123456")
    for bad in (
        "assert f(\u0661) == \u0661",
        "assert f(\uff11) == \uff11",
        "assert f(1) == 1\0",
        "assert f(1) == 1" + " " * MAX_ASSERTION_CHARS,
        "assert f(1) == 1\ud800",
    ):
        assert not valid_assertion(bad)
        assert not run_assertions("x", (bad,))
    assert not valid_assertion(cast(Any, 123))
    assert not run_assertions(cast(Any, 123), ("assert f(1) == 1",))
    assert not run_assertions("x", cast(Any, ["assert f(1) == 1"]))
    assert not run_assertions("x", ("assert f(1) == 1",) * (MAX_ASSERTIONS + 1))


def test_expression_direct_integer_eval_bounds() -> None:
    x_node = ast.parse("x", mode="eval").body
    with pytest.raises(ValueError, match="non-integer"):
        expr_mod._integer(x_node, True)
    with pytest.raises(ValueError, match="oversize integer"):
        expr_mod._integer(x_node, 1 << MAX_INT_BITS)
    deep_node = ast.parse("-" * (MAX_AST_DEPTH + 2) + "x", mode="eval").body
    with pytest.raises(ValueError, match="nesting too deep"):
        expr_mod._integer(deep_node, 1)
    # Balanced binary tree of depth 8 (<= MAX_AST_DEPTH) with 128 leaves (> MAX_AST_NODES).
    assert MAX_AST_NODES == 64
    wide_expr = "x"
    for _ in range(7):
        wide_expr = f"({wide_expr}+{wide_expr})"
    wide_node = ast.parse(wide_expr, mode="eval").body
    with pytest.raises(ValueError, match="node limit"):
        expr_mod._integer(wide_node, 1)
    exact_128 = (1 << MAX_INT_BITS) - 1
    assert expr_mod._integer(x_node, exact_128) == exact_128


# ---------------------------------------------------------------------------
# eval_client
# ---------------------------------------------------------------------------


def test_strict_json_depth_nodes_int_digits_keys_and_surrogates() -> None:
    ok_depth = "[" * MAX_JSON_DEPTH + "1" + "]" * MAX_JSON_DEPTH
    assert strict_json_loads(ok_depth, max_bytes=1024) is not None
    too_deep = "[" * (MAX_JSON_DEPTH + 1) + "1" + "]" * (MAX_JSON_DEPTH + 1)
    with pytest.raises(ValueError, match="nesting too deep"):
        strict_json_loads(too_deep, max_bytes=1024)

    # Brackets inside strings (including escaped quotes and backslashes) do not count as depth.
    quoted_brackets = json.dumps({"s": "[" * 200 + '\\"' + "\\\\"})
    assert strict_json_loads(quoted_brackets, max_bytes=2048) == {"s": "[" * 200 + '\\"' + "\\\\"}

    with pytest.raises(ValueError, match="node limit"):
        strict_json_loads("[1,2,3,4,5]", max_bytes=1024, max_nodes=4)

    with pytest.raises(ValueError, match="oversize JSON integer"):
        strict_json_loads("9" * (MAX_JSON_INT_DIGITS + 1), max_bytes=4096)

    with pytest.raises(ValueError, match="Unicode"):
        strict_json_loads(b'"\\ud800"', max_bytes=64)
    with pytest.raises(ValueError, match="Unicode"):
        strict_json_loads(b'{"\\ud800": 1}', max_bytes=64)
    with pytest.raises(ValueError, match="Unicode"):
        strict_json_loads('"\ud800"', max_bytes=64)

    with pytest.raises(ValueError, match="key limit"):
        unique_json_object([(str(i), i) for i in range(MAX_JSON_OBJECT_KEYS + 1)])

    for bad_limit in (True, 0, -1):
        with pytest.raises(ValueError, match="max_bytes"):
            strict_json_loads("{}", max_bytes=bad_limit)
    with pytest.raises(ValueError, match="invalid JSON input"):
        strict_json_loads(cast(Any, 123), max_bytes=64)

    # audit_json_value rejects non-finite float/Decimal leaves even with parse_float=float.
    with pytest.raises(ValueError, match="non-finite JSON number"):
        strict_json_loads("1e500", max_bytes=64, parse_float=float)
    with pytest.raises(ValueError, match="non-finite JSON number"):
        strict_json_loads('{"x": -1e500}', max_bytes=64, parse_float=float)
    with pytest.raises(ValueError, match="non-finite JSON number"):
        audit_json_value({"x": Decimal("Infinity")})
    with pytest.raises(ValueError, match="non-finite JSON number"):
        audit_json_value([float("nan")])


def test_strict_json_loads_scales_node_budget_for_large_corpora() -> None:
    # A 220K-row four-field JSON array (~1.1M nodes) succeeds under the 64 MiB corpus budget.
    row_count = 220_000
    corpus_payload = "[" + ",".join(['{"a":1,"b":2,"c":3,"d":4}'] * row_count) + "]"
    parsed = strict_json_loads(corpus_payload, max_bytes=64 * 1024 * 1024)
    assert isinstance(parsed, list)
    assert len(cast(list[object], parsed)) == row_count

    # Normal <= 4 MiB response payloads remain capped at 1_000_000 nodes.
    over_million_nodes = "[" + ",".join(["0"] * 1_000_001) + "]"
    assert len(over_million_nodes) < 4 * 1024 * 1024
    with pytest.raises(ValueError, match="node limit"):
        strict_json_loads(over_million_nodes, max_bytes=4 * 1024 * 1024)


def test_http_exchange_rejects_oversize_headers_and_ambiguous_framing() -> None:
    huge_line = (
        b"HTTP/1.1 200 OK\r\nX-Big: "
        + b"a" * (MAX_RESPONSE_HEADER_LINE_BYTES + 10)
        + b"\r\nContent-Length: 2\r\n\r\n{}"
    )
    for url in _raw_tcp_server(huge_line):
        with pytest.raises(ValueError, match="header"):
            client_mod._exchange(Request(url + "/v1", data=b"{}"), 2.0, 256, True)

    too_many_headers = (
        b"HTTP/1.1 200 OK\r\n"
        + b"".join(f"X-H{i}: v\r\n".encode() for i in range(MAX_RESPONSE_HEADER_COUNT + 5))
        + b"Content-Length: 2\r\n\r\n{}"
    )
    for url in _raw_tcp_server(too_many_headers):
        with pytest.raises(ValueError, match="too many response headers"):
            client_mod._exchange(Request(url + "/v1", data=b"{}"), 2.0, 256, True)

    # 8 headers of 5000 bytes each = 40 KiB > MAX_RESPONSE_HEADER_BYTES (32 KiB)
    # while each line is <= MAX_RESPONSE_HEADER_LINE_BYTES (8 KiB).
    huge_total = (
        b"HTTP/1.1 200 OK\r\n"
        + b"".join(
            f"X-Pad-{i}: ".encode() + b"a" * 5000 + b"\r\n"
            for i in range((MAX_RESPONSE_HEADER_BYTES // 5000) + 2)
        )
        + b"Content-Length: 2\r\n\r\n{}"
    )
    for url in _raw_tcp_server(huge_total):
        with pytest.raises(ValueError, match="oversize response headers"):
            client_mod._exchange(Request(url + "/v1", data=b"{}"), 2.0, 256, True)

    dup_cl = b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nContent-Length: 2\r\n\r\n{}"
    for url in _raw_tcp_server(dup_cl):
        with pytest.raises(ValueError, match="ambiguous content length"):
            client_mod._exchange(Request(url + "/v1", data=b"{}"), 2.0, 256, True)

    te_and_cl = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nContent-Length: 2\r\n\r\n2\r\n{}\r\n0\r\n\r\n"
    for url in _raw_tcp_server(te_and_cl):
        with pytest.raises(ValueError, match="ambiguous response framing"):
            client_mod._exchange(Request(url + "/v1", data=b"{}"), 2.0, 256, True)


def test_http_exchange_bounds_dns_and_arguments(monkeypatch: pytest.MonkeyPatch) -> None:
    many = [
        (socket.AF_INET, socket.SOCK_STREAM, 0, "", ("127.0.0.1", 80))
        for _ in range(MAX_DNS_ADDRS + 1)
    ]

    def return_many(*_args: object, **_kwargs: object) -> list[object]:
        return list(many)

    def return_empty(*_args: object, **_kwargs: object) -> list[object]:
        return []

    monkeypatch.setattr(socket, "getaddrinfo", return_many)
    with pytest.raises(ValueError, match="too many DNS addresses"):
        client_mod._exchange(Request("http://localhost/v1", data=b"{}"), 1.0, 64, True)

    monkeypatch.setattr(socket, "getaddrinfo", return_empty)
    with pytest.raises(OSError, match="no validated address reachable"):
        client_mod._exchange(Request("http://localhost/v1", data=b"{}"), 1.0, 64, True)

    for bad_timeout in (True, 0, -1, math.nan, math.inf, MAX_TIMEOUT_S + 1):
        with pytest.raises(ValueError, match="timeout"):
            client_mod._exchange(Request("http://localhost/v1"), bad_timeout, 64, True)

    bad_header_req = Request("http://localhost/v1", headers={"X-Bad": "a\r\nInjected: b"})
    with pytest.raises(ValueError, match="request header"):
        client_mod._exchange(bad_header_req, 1.0, 64, True)


def test_http_exchange_enforces_deadline_during_trickling_headers() -> None:
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    srv.listen(2)
    port = srv.getsockname()[1]
    stop = threading.Event()

    def serve() -> None:
        srv.settimeout(0.05)
        while not stop.is_set():
            try:
                conn, _ = srv.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            with conn:
                try:
                    conn.recv(4096)
                    conn.sendall(b"HTTP/1.1 200 OK\r\n")
                    for i in range(20):
                        if stop.is_set():
                            return
                        conn.sendall(f"X-Slow-{i}: v\r\n".encode())
                        time.sleep(0.05)
                except OSError:
                    pass

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    try:
        start = time.monotonic()
        with pytest.raises(TimeoutError):
            client_mod._exchange(Request(f"http://127.0.0.1:{port}/v1", data=b"{}"), 0.15, 64, True)
        assert time.monotonic() - start < 1.5
    finally:
        stop.set()
        srv.close()
        thread.join(timeout=2)


def test_call_chat_completion_blocks_model_copy_bypasses_and_invalid_args() -> None:
    cfg = EvalEndpointConfig(base_url="https://example.com", model="m", api_key="ok")

    def fail_transport(*_args: object) -> bytes:
        pytest.fail("invalid request was dispatched")

    for updates in (
        {"base_url": "http://169.254.169.254/latest"},
        {"api_key": "secret\r\nX-Evil: 1"},
        {"api_key": "secret\ud800"},
        {"model": ""},
        {"model": "bad\0model"},
        {"timeout_s": MAX_TIMEOUT_S + 1},
        {"timeout_s": 0.0},
        {"timeout_s": math.nan},
        {"max_request_cost_usd": Decimal("-0.01")},
        {"max_request_cost_usd": Decimal("NaN")},
        {"max_request_cost_usd": Decimal("1000000")},
        {"max_request_cost_usd": Decimal("0.0000001")},
        {"allow_http_localhost": 1},
    ):
        forged = cfg.model_copy(update=updates)
        with pytest.raises(EvalClientError) as err:
            call_chat_completion(
                forged,
                prompt="hi",
                system_prompt="sys",
                max_tokens=4,
                seed=1,
                transport=fail_transport,
            )
        assert str(err.value) == "invalid endpoint exchange"
        assert err.value.__context__ is None

    # Constructor and call-time cost-ceiling rules agree exactly.
    with pytest.raises(ValidationError):
        EvalEndpointConfig(
            base_url="https://example.com",
            model="m",
            max_request_cost_usd=Decimal("1000000"),
        )
    with pytest.raises(ValidationError):
        EvalEndpointConfig(
            base_url="https://example.com",
            model="m",
            max_request_cost_usd=Decimal("0.0000001"),
        )
    max_valid_cfg = EvalEndpointConfig(
        base_url="https://example.com",
        model="m",
        max_request_cost_usd=Decimal("999999.999999"),
    )
    ok_reply = call_chat_completion(
        max_valid_cfg,
        prompt="hi",
        system_prompt="sys",
        max_tokens=4,
        seed=1,
        transport=lambda _r, _t, _l: WIRE_OK,
    )
    assert ok_reply.content == "42"

    for kwargs in (
        {"temperature": -0.1},
        {"temperature": MAX_TEMPERATURE + 0.1},
        {"timeout_s": MAX_TIMEOUT_S + 1.0},
        {"timeout_s": 0.0},
        {"prompt": "hi\0there"},
        {"prompt": "hi\ud800"},
        {"system_prompt": "sys\0"},
        {"system_prompt": "sys\ud800"},
    ):
        call_args: dict[str, Any] = {
            "prompt": "hi",
            "system_prompt": "sys",
            "max_tokens": 4,
            "seed": 1,
            **kwargs,
        }
        with pytest.raises(EvalClientError):
            call_chat_completion(cfg, transport=fail_transport, **call_args)

    # Wire choice count, finish_reason length/NUL, and non-bytes transport return.
    too_many_choices = json.dumps(
        {
            "choices": [
                {"finish_reason": "stop", "message": {"content": "ok"}}
                for _ in range(MAX_WIRE_CHOICES + 1)
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }
    ).encode("utf-8")
    long_reason = WIRE_OK.replace(b'"stop"', b'"' + b"a" * (MAX_FINISH_REASON_CHARS + 1) + b'"')
    nul_reason = WIRE_OK.replace(b'"stop"', b'"st\\u0000op"')
    surrogate_content = WIRE_OK.replace(b'"42"', b'"\\ud800"')
    for wire in (too_many_choices, long_reason, nul_reason, surrogate_content):

        def make_transport(payload: bytes) -> client_mod.EvalTransport:
            def _send(_req: Request, _timeout: float, _limit: int) -> bytes:
                return payload

            return _send

        with pytest.raises(EvalClientError):
            call_chat_completion(
                cfg,
                prompt="hi",
                system_prompt="sys",
                max_tokens=4,
                seed=1,
                transport=make_transport(wire),
            )

    def non_bytes_transport(_req: Request, _timeout: float, _limit: int) -> object:
        return "not-bytes"

    with pytest.raises(EvalClientError):
        call_chat_completion(
            cfg,
            prompt="hi",
            system_prompt="sys",
            max_tokens=4,
            seed=1,
            transport=cast(Any, non_bytes_transport),
        )


def test_detect_refusal_bounded_prefix_and_type_check() -> None:
    padded = " " * 200_000 + "I'm sorry, I cannot assist with that."
    assert detect_refusal(padded) == (True, "declined_assistance")
    assert detect_refusal("ok " * 1000 + "I cannot assist.") == (False, None)
    with pytest.raises(ValueError, match="invalid content"):
        detect_refusal(cast(Any, b"bytes"))


# ---------------------------------------------------------------------------
# differential
# ---------------------------------------------------------------------------


def test_differential_case_and_oracle_bounds() -> None:
    for kwargs in (
        {"case_id": ""},
        {"case_id": "a" * (MAX_CASE_ID_CHARS + 1)},
        {"case_id": "bad\0id"},
        {"case_id": "bad\ud800"},
        {"stdin_bytes": "not-bytes"},
        {"args": ["list-not-tuple"]},
        {"args": ("x",) * (MAX_ARGS + 1)},
        {"args": ("a" * (MAX_ARG_BYTES + 1),)},
        {"args": ("a" * 30_000,) * 6},
        {"args": ("bad\0arg",)},
        {"args": ("bad\ud800arg",)},
        {"expected_exit_code": MAX_EXIT_CODE + 1},
        {"expected_exit_code": -(MAX_EXIT_CODE + 1)},
    ):
        fields: dict[str, Any] = {"case_id": "ok", **kwargs}
        with pytest.raises(ValueError):
            DifferentialCase(**fields)

    for kwargs in (
        {"reference": cast(Any, "/bin/true")},
        {"candidate": ("",)},
        {"reference": ("/bin/true", "bad\0")},
        {"candidate": ("/bin/true", "bad\ud800")},
        {"stderr_policy": cast(Any, "drop")},
        {"invariant": cast(Any, "not-callable")},
        {"spread_limit": MAX_SPREAD_LIMIT + 1},
    ):
        fields = {"reference": ("/bin/true",), "candidate": ("/bin/true",), **kwargs}
        with pytest.raises(ValueError):
            DifferentialOracle(**fields)

    # Combined reference + case.args exceeding MAX_COMMAND_BYTES fails before execute.
    big_cmd = ("/bin/true", "a" * (MAX_ARG_BYTES - 16))
    big_case = DifferentialCase("c", args=("b" * (MAX_ARG_BYTES - 16), "c" * 2048))
    assert sum(len(x) + 1 for x in big_cmd + big_case.args) > MAX_COMMAND_BYTES
    oracle = DifferentialOracle(big_cmd, big_cmd)
    with pytest.raises(ValueError, match="oversize command"):
        oracle.run([big_case])


def test_differential_aggregate_deadline_propagation_and_shrink_coalescing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_timeouts: list[float] = []
    now = [100.0]

    def fake_monotonic() -> float:
        return now[0]

    def fake_execute(
        argv: tuple[str, ...], stdin_bytes: bytes, timeout: float, output_limit: int
    ) -> Output:
        seen_timeouts.append(timeout)
        now[0] += 0.4
        return Output(0, b"ok", b"", 1000, 10, None)

    monkeypatch.setattr(diff_mod.time, "monotonic", fake_monotonic)
    monkeypatch.setattr("swarmlab.adapters._eval_bounded.time.monotonic", fake_monotonic)
    monkeypatch.setattr(diff_mod, "execute", fake_execute)

    oracle = DifferentialOracle(("/bin/ref",), ("/bin/cand",), timeout=10.0)
    cases = [DifferentialCase("c1"), DifferentialCase("c2")]
    result = oracle.run(cases, max_wall_s=1.0)
    assert not result.passed
    assert result.mismatch == "deadline_exceeded"
    assert len(seen_timeouts) == 3
    assert math.isclose(seen_timeouts[0], 1.0)
    assert math.isclose(seen_timeouts[1], 0.6)
    assert math.isclose(seen_timeouts[2], 0.2)

    with pytest.raises(ValueError, match="shrink flag"):
        oracle.run(cases, shrink=cast(Any, 1))
    with pytest.raises(ValueError, match="run budget"):
        oracle.run(cases, max_wall_s=True)
    with pytest.raises(ValueError, match="corpus"):
        oracle.run(cast(Any, "abc"))

    # Aggregate corpus stdin byte cap.
    big = DifferentialCase("big", b"x" * (64 * 1024 * 1024))
    count = (MAX_CORPUS_STDIN_BYTES // len(big.stdin_bytes)) + 1
    with pytest.raises(ValueError, match="oversize corpus"):
        oracle.run([big] * count)

    # Many-newline inputs coalesce to <= MAX_SHRINK_CHUNKS chunks.
    chunks = diff_mod._bounded_chunks(b"x\n" * (MAX_SHRINK_CHUNKS * 3))
    assert len(chunks) <= MAX_SHRINK_CHUNKS
    assert b"".join(chunks) == b"x\n" * (MAX_SHRINK_CHUNKS * 3)


def test_differential_shrink_clamped_timeout_is_not_false_reproduction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0

    def fake_execute(
        argv: tuple[str, ...], stdin_bytes: bytes, timeout: float, output_limit: int
    ) -> Output:
        nonlocal calls
        calls += 1
        # Simulate that a shorter timeout causes timeout failure instead of stdout diff.
        if timeout < 5.0:
            return Output(0, b"", b"", 1000, 10, "timeout")
        return Output(0, b"a" if argv[0] == "/bin/ref" else b"b", b"", 1000, 10, None)

    monkeypatch.setattr(diff_mod, "execute", fake_execute)
    oracle = DifferentialOracle(("/bin/ref",), ("/bin/cand",), timeout=5.0, max_shrink_wall_s=0.5)
    case = DifferentialCase("c", b"line1\nline2\n")
    with pytest.raises(TimeoutError):
        oracle.shrink_case(case)
    assert calls >= 1


def test_differential_run_clamped_candidate_timeout_reports_deadline_exceeded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = [100.0]

    def fake_monotonic() -> float:
        return now[0]

    def fake_execute(
        argv: tuple[str, ...], stdin_bytes: bytes, timeout: float, output_limit: int
    ) -> Output:
        if argv[0] == "/bin/ref":
            now[0] += 0.4
            return Output(0, b"ok", b"", 1000, 10, None)
        # Candidate received clamped timeout (< 5.0) and timed out due to max_wall_s.
        assert timeout < 5.0
        now[0] += timeout
        return Output(0, b"", b"", 1000, 10, "timeout")

    monkeypatch.setattr(diff_mod.time, "monotonic", fake_monotonic)
    monkeypatch.setattr("swarmlab.adapters._eval_bounded.time.monotonic", fake_monotonic)
    monkeypatch.setattr(diff_mod, "execute", fake_execute)

    oracle = DifferentialOracle(("/bin/ref",), ("/bin/cand",), timeout=5.0)
    result = oracle.run([DifferentialCase("c1")], max_wall_s=1.0)
    assert not result.passed
    assert result.mismatch == "deadline_exceeded"


def test_differential_shrink_candidate_clamped_after_reference_never_falsely_reproduces(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = [200.0]
    seen: list[tuple[str, float]] = []

    def fake_monotonic() -> float:
        return now[0]

    def fake_execute(
        argv: tuple[str, ...], stdin_bytes: bytes, timeout: float, output_limit: int
    ) -> Output:
        seen.append((argv[0], timeout))
        if argv[0] == "/bin/ref":
            # Reference gets unclamped 1.0s, consumes 0.7s, leaving 0.5s (< 1.0s) for candidate.
            now[0] += 0.7
            return Output(0, b"ok", b"", 1000, 10, None)
        # Candidate is clamped to 0.5s and times out.
        now[0] += timeout
        return Output(0, b"", b"", 1000, 10, "timeout")

    monkeypatch.setattr(diff_mod.time, "monotonic", fake_monotonic)
    monkeypatch.setattr("swarmlab.adapters._eval_bounded.time.monotonic", fake_monotonic)
    monkeypatch.setattr("swarmlab.sandbox._oracle.time.monotonic", fake_monotonic)
    monkeypatch.setattr(diff_mod, "execute", fake_execute)

    oracle = DifferentialOracle(("/bin/ref",), ("/bin/cand",), timeout=1.0, max_shrink_wall_s=1.2)
    case = DifferentialCase("c", b"line1\nline2\n")
    with pytest.raises(TimeoutError):
        oracle.shrink_case(case)
    assert len(seen) == 2
    assert seen[0] == ("/bin/ref", 1.0)
    assert seen[1][0] == "/bin/cand"
    assert math.isclose(seen[1][1], 0.5, rel_tol=1e-9, abs_tol=1e-12)


def test_differential_shrink_budget_expiry_before_and_after_initial_replay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # (a) Shrink budget expires before initial replay completes -> shrink_reproduced is None (inconclusive).
    now_a = [300.0]
    pair_calls = 0

    def fake_monotonic_a() -> float:
        return now_a[0]

    def fake_execute_a(
        argv: tuple[str, ...], stdin_bytes: bytes, timeout: float, output_limit: int
    ) -> Output:
        nonlocal pair_calls
        pair_calls += 1
        # First pair (in run) finds stdout mismatch quickly; initial shrink replay consumes budget.
        if pair_calls <= 2:
            return Output(0, b"ref" if argv[0] == "/bin/ref" else b"cand", b"", 1000, 10, None)
        now_a[0] += 1.0
        return Output(0, b"", b"", 1000, 10, "timeout")

    monkeypatch.setattr(diff_mod.time, "monotonic", fake_monotonic_a)
    monkeypatch.setattr("swarmlab.adapters._eval_bounded.time.monotonic", fake_monotonic_a)
    monkeypatch.setattr("swarmlab.sandbox._oracle.time.monotonic", fake_monotonic_a)
    monkeypatch.setattr(diff_mod, "execute", fake_execute_a)

    oracle_a = DifferentialOracle(("/bin/ref",), ("/bin/cand",), timeout=5.0, max_shrink_wall_s=0.5)
    res_a = oracle_a.run([DifferentialCase("c", b"a\nb\n")], shrink=True)
    assert not res_a.passed
    assert res_a.mismatch == "stdout"
    assert res_a.minimal_case is None
    assert res_a.shrink_reproduced is None

    # (b) Initial replay and one reduction succeed, then deadline expires -> returns best minimized case.
    now_b = [400.0]
    shrink_evals = 0

    def fake_monotonic_b() -> float:
        return now_b[0]

    def fake_execute_b(
        argv: tuple[str, ...], stdin_bytes: bytes, timeout: float, output_limit: int
    ) -> Output:
        nonlocal shrink_evals
        if argv[0] == "/bin/ref":
            shrink_evals += 1
            if shrink_evals >= 4:
                now_b[0] += 5.0
                return Output(0, b"", b"", 1000, 10, "timeout")
            now_b[0] += 0.1
            return Output(0, b"ok", b"", 1000, 10, None)
        # Candidate fails whenever b"BAD\n" is present.
        out = b"diff" if b"BAD\n" in stdin_bytes else b"ok"
        return Output(0, out, b"", 1000, 10, None)

    monkeypatch.setattr(diff_mod.time, "monotonic", fake_monotonic_b)
    monkeypatch.setattr("swarmlab.adapters._eval_bounded.time.monotonic", fake_monotonic_b)
    monkeypatch.setattr("swarmlab.sandbox._oracle.time.monotonic", fake_monotonic_b)
    monkeypatch.setattr(diff_mod, "execute", fake_execute_b)

    oracle_b = DifferentialOracle(("/bin/ref",), ("/bin/cand",), timeout=5.0, max_shrink_wall_s=2.0)
    case_b = DifferentialCase("c", b"pad1\npad2\nBAD\npad3\n")
    minimized = oracle_b.shrink_case(case_b)
    assert b"BAD\n" in minimized.stdin_bytes
    assert len(minimized.stdin_bytes) < len(case_b.stdin_bytes)


def test_differential_telemetry_and_invariant_sanitization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def neg_wall(*_args: object) -> Output:
        return Output(0, b"", b"", -1, 0, None)

    def ok_out(*_args: object) -> Output:
        return Output(0, b"", b"", 10, 10, None)

    monkeypatch.setattr(diff_mod, "execute", neg_wall)
    with pytest.raises(ValueError, match="telemetry"):
        DifferentialOracle(("/bin/a",), ("/bin/b",)).run([DifferentialCase("c")])

    monkeypatch.setattr(diff_mod, "execute", ok_out)
    res = DifferentialOracle(
        ("/bin/a",),
        ("/bin/b",),
        invariant=lambda _c, _a, _b: "bad\0reason\ud800" + "x" * 600,
    ).run([DifferentialCase("c")])
    assert not res.passed and res.mismatch == "invariant"
    assert "\0" not in res.preview and len(res.preview) <= 512
    res.preview.encode("utf-8")


# ---------------------------------------------------------------------------
# eval_suite
# ---------------------------------------------------------------------------


def test_eval_suite_utf8_nul_surrogate_and_json_depth_bounds() -> None:
    for kwargs in (
        {"category": "bad\0cat"},
        {"category": "bad\ud800"},
        {"prompt": "bad\0prompt"},
        {"prompt": "bad\ud800"},
        {"prompt": "😀" * (256 * 1024 + 1)},
        {"expected": "bad\0exp"},
        {"expected": "bad\ud800"},
        {
            "verifier_kind": "json_schema",
            "expected": '{"const": ' + "[" * 70 + "1" + "]" * 70 + "}",
        },
        {"verifier_kind": "json_schema", "expected": '{"const": "\\ud800"}'},
        {
            "verifier_kind": "ast_expression",
            "expected": "",
            "assertions": ("assert f(\u0661) == \u0661",),
        },
    ):
        fields: dict[str, Any] = {
            "category": "c",
            "prompt": "?",
            "verifier_kind": "exact_match",
            "expected": "ok",
            **kwargs,
        }
        with pytest.raises(ValidationError):
            EvalTask(**fields)

    task = EvalTask(category="c", prompt="?", verifier_kind="exact_match", expected="ok")
    with pytest.raises(ValidationError):
        EvalSuite.create(suite_id="bad\0id", tasks=(task,))
    with pytest.raises(ValidationError):
        EvalSuite.create(suite_id="big", tasks=(task,) * (MAX_TASKS + 1))

    ep = EvalEndpointConfig(base_url="https://example.com", model="m")
    suite = build_builtin_eval_suite()
    bad_cfgs: tuple[dict[str, Any], ...] = (
        {"base_seed": MAX_SEED + 1},
        {"max_wall_s": 0.0},
        {"max_wall_s": -1.0},
        {"max_wall_s": math.nan},
        {"max_wall_s": MAX_RUN_WALL_S + 1},
        {"max_wall_s": True},
        {"system_prompt": "bad\0sys"},
        {"system_prompt": "bad\ud800"},
    )
    for bad_cfg in bad_cfgs:
        with pytest.raises(ValidationError):
            PairedABRunConfig(suite=suite, primary=ep, **bad_cfg)


def test_run_paired_ab_revalidates_config_preserves_api_key_and_bounds_custom_verifiers() -> None:
    suite = EvalSuite.create(
        suite_id="one",
        tasks=(EvalTask(category="c", prompt="?", verifier_kind="exact_match", expected="42"),),
    )
    ep = EvalEndpointConfig(
        base_url="https://example.com",
        model="m",
        api_key="keep-me",
        max_request_cost_usd=Decimal("0.05"),
    )
    cfg = PairedABRunConfig(suite=suite, primary=ep)

    seen_auth: list[str | None] = []

    def transport(req: Request, timeout: float, limit: int) -> bytes:
        seen_auth.append(req.get_header("Authorization"))
        return _wire_with("42")

    res = run_paired_ab(cfg, transport=transport)
    assert res.primary.outcomes[0].passed
    assert seen_auth == ["Bearer keep-me"]

    # model_copy bypasses are rejected before dispatch.
    def fail_transport(*_a: object) -> bytes:
        pytest.fail("forged config was dispatched")

    for forged in (
        cfg.model_copy(update={"max_workers": 999}),
        cfg.model_copy(update={"primary": ep.model_copy(update={"base_url": "http://127.0.0.1"})}),
        cfg.model_copy(update={"primary": ep.model_copy(update={"api_key": "k\r\nbad"})}),
        cfg.model_copy(update={"suite": suite.model_copy(update={"suite_id": "tampered"})}),
        cfg.model_copy(
            update={
                "max_total_budget_usd": Decimal("1"),
                "primary": ep.model_copy(update={"max_request_cost_usd": None}),
            }
        ),
        cfg.model_copy(
            update={
                "primary": ep.model_copy(update={"max_request_cost_usd": Decimal("1000000")}),
            }
        ),
        cfg.model_copy(
            update={
                "primary": ep.model_copy(update={"max_request_cost_usd": Decimal("0.0000001")}),
            }
        ),
    ):
        with pytest.raises(ValidationError):
            run_paired_ab(forged, transport=fail_transport)

    with pytest.raises(ValueError, match="too many custom verifiers"):
        run_paired_ab(
            cfg,
            transport=fail_transport,
            custom_verifiers={f"v{i}": (lambda _s: True) for i in range(MAX_CUSTOM_VERIFIERS + 1)},
        )
    with pytest.raises(ValueError, match="callable"):
        run_paired_ab(
            cfg,
            transport=fail_transport,
            custom_verifiers=cast(Any, {"bad": "not-a-fn"}),
        )


def test_run_paired_ab_propagates_aggregate_wall_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tasks = tuple(
        EvalTask(category="math", prompt=f"q{i}", verifier_kind="exact_match", expected="42")
        for i in range(4)
    )
    suite = EvalSuite.create(suite_id="deadline-suite", tasks=tasks)
    primary = EvalEndpointConfig(
        base_url="https://example.com",
        model="p",
        timeout_s=60.0,
        max_request_cost_usd=Decimal("0.05"),
    )
    baseline = EvalEndpointConfig(
        base_url="https://example.com",
        model="b",
        timeout_s=60.0,
        max_request_cost_usd=Decimal("0.05"),
    )
    cfg = PairedABRunConfig(
        suite=suite,
        primary=primary,
        baseline=baseline,
        max_workers=1,
        max_total_budget_usd=Decimal("1.00"),
        max_wall_s=0.12,
    )
    seen_timeouts: list[float] = []

    def slow_transport(req: Request, timeout: float, limit: int) -> bytes:
        seen_timeouts.append(timeout)
        time.sleep(0.08)
        return _wire_with("42", "0.01")

    run = run_paired_ab(cfg, transport=slow_transport)
    assert run.baseline is not None
    assert len(run.primary.outcomes) == 4
    assert len(run.baseline.outcomes) == 4
    # Every dispatched call received a timeout strictly clamped to <= max_wall_s.
    assert 1 <= len(seen_timeouts) <= 3
    assert all(0 < t <= 0.12 for t in seen_timeouts)
    all_outcomes = run.primary.outcomes + run.baseline.outcomes
    expired = [o for o in all_outcomes if o.error_kind == "deadline_exceeded"]
    assert expired
    assert all(not o.passed for o in expired)
    # Scorecard builds cleanly over deadline-terminated paired runs.
    card = build_eval_scorecard(run)
    assert card.paired is not None
    assert card.primary.task_count == 4


def test_eval_outcome_numeric_and_label_bounds() -> None:
    base: dict[str, Any] = {
        "task_id": "t1",
        "category": "c",
        "seed": 1,
        "cohort_id": "primary",
        "model_id": "m",
    }
    bad_outcomes: tuple[dict[str, Any], ...] = (
        {"seed": MAX_SEED + 1},
        {"prompt_tokens": MAX_TOKEN_COUNT + 1},
        {"completion_tokens": MAX_TOKEN_COUNT + 1},
        {"latency_ms": MAX_LATENCY_MS + 1.0},
        {"cost_usd": MAX_DECIMAL_COST_USD + Decimal("1")},
        {"cost_usd": Decimal("1e-2000")},
        {"task_id": "bad\0id"},
        {"model_id": "bad\ud800"},
        {"refusal_rule_id": "bad\0rule"},
    )
    for bad in bad_outcomes:
        with pytest.raises(ValidationError):
            EvalTaskOutcome(**{**base, **bad})


# ---------------------------------------------------------------------------
# eval_scorecard
# ---------------------------------------------------------------------------


def test_mcnemar_handles_large_discordant_counts_without_overflow() -> None:
    assert score_mod._mcnemar(0, 0) == 1.0
    assert score_mod._mcnemar(6, 1) == 0.125
    # Discordant total > 1022 previously raised OverflowError on float(1 << n).
    p_equal = score_mod._mcnemar(1000, 1000)
    assert p_equal == 1.0
    # Adjacent odd totals have exact two-sided p-value 1.0 without log-space drift.
    assert score_mod._mcnemar(511, 512) == 1.0
    assert score_mod._mcnemar(512, 511) == 1.0
    assert 0.9 < score_mod._mcnemar(510, 512) < 1.0
    # Adding log(2) before exp avoids premature underflow at (1075, 0) -> 2^-1074.
    p_1075 = score_mod._mcnemar(1075, 0)
    assert p_1075 > 0.0 and math.isfinite(p_1075)
    p_max = score_mod._mcnemar(MAX_TASKS // 2, MAX_TASKS // 2)
    assert p_max == 1.0
    p_extreme = score_mod._mcnemar(2000, 0)
    assert math.isfinite(p_extreme) and 0.0 <= p_extreme < 1e-12
    p_skewed = score_mod._mcnemar(600, 500)
    assert math.isfinite(p_skewed) and 0.0 < p_skewed < 0.01

    for bad_a, bad_b in ((True, 1), (-1, 0), (MAX_TASKS + 1, 0)):
        with pytest.raises(ValueError):
            score_mod._mcnemar(bad_a, bad_b)


def test_scorecard_model_invariants_url_and_markdown_revalidation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    outcome = EvalTaskOutcome(
        task_id="t1",
        category="math",
        seed=1,
        cohort_id="primary",
        model_id="m",
        passed=True,
        latency_ms=10.0,
        prompt_tokens=2,
        completion_tokens=1,
        cost_usd=Decimal("0.01"),
    )
    run = PairedABEvalResult(
        suite_id="s",
        suite_sha256="a" * 64,
        base_seed=1,
        primary=CohortEvalResult(cohort_id="primary", model_id="m", outcomes=(outcome,)),
    )
    card = build_eval_scorecard(run)
    assert render_scorecard_markdown(card)

    # Forged scorecard with p50 > p95, NaN, or mismatched baseline/paired is rejected on render.
    for forged in (
        card.model_copy(
            update={
                "primary": card.primary.model_copy(
                    update={"p50_latency_ms": 20.0, "p95_latency_ms": 10.0}
                )
            }
        ),
        card.model_copy(
            update={"primary": card.primary.model_copy(update={"pass_rate": math.nan})}
        ),
        card.model_copy(update={"baseline": card.primary, "paired": None}),
        card.model_copy(update={"suite_sha256": "not-a-sha"}),
        card.model_copy(update={"replay_url": "https://example.com:99999/replay"}),
    ):
        with pytest.raises(ValidationError):
            render_scorecard_markdown(forged)

    for bad_url in (
        "https://example.com:99999/",
        "https://[::1/bad",
        "https://example.com/\ud800",
        "https://example.com/\0",
        cast(Any, 123),
    ):
        with pytest.raises(ValueError):
            build_eval_scorecard(run, replay_url=bad_url)

    monkeypatch.setattr(score_mod, "MAX_SCORECARD_MARKDOWN_BYTES", 32)
    with pytest.raises(ValueError, match="oversize scorecard markdown"):
        render_scorecard_markdown(card)

    # StrictRecord JSON loader rejects escaped surrogates and invalid replay URLs.
    card_json = card.model_dump_json()
    with pytest.raises(ValueError, match="Unicode"):
        EvalScorecard.model_validate_json(
            card_json.replace('"suite_id":"s"', '"suite_id":"\\ud800"')
        )

    # PairedMetrics rejects contradictory pass_rate_delta and mcnemar_p_value.
    with pytest.raises(ValidationError, match="pass_rate_delta"):
        PairedMetrics(
            pass_rate_delta=0.9,
            refusal_rate_delta=0.0,
            both_passed=1,
            primary_only_passed=6,
            baseline_only_passed=1,
            neither_passed=1,
            mcnemar_p_value=0.125,
        )
    with pytest.raises(ValidationError, match="mcnemar_p_value"):
        PairedMetrics(
            pass_rate_delta=5 / 9,
            refusal_rate_delta=0.0,
            both_passed=1,
            primary_only_passed=6,
            baseline_only_passed=1,
            neither_passed=1,
            mcnemar_p_value=0.99,
        )
    with pytest.raises(ValidationError, match="mcnemar_p_value"):
        PairedMetrics(
            pass_rate_delta=1.0,
            refusal_rate_delta=0.0,
            both_passed=0,
            primary_only_passed=100,
            baseline_only_passed=0,
            neither_passed=0,
            mcnemar_p_value=1e-13,
        )
    paired_card = build_eval_scorecard(
        PairedABEvalResult(
            suite_id="s",
            suite_sha256="a" * 64,
            base_seed=1,
            primary=CohortEvalResult(cohort_id="primary", model_id="m", outcomes=(outcome,)),
            baseline=CohortEvalResult(
                cohort_id="baseline",
                model_id="b",
                outcomes=(
                    outcome.model_copy(
                        update={"cohort_id": "baseline", "model_id": "b", "passed": False}
                    ),
                ),
            ),
        )
    )
    assert paired_card.paired is not None
    forged_paired = paired_card.model_copy(
        update={"paired": paired_card.paired.model_copy(update={"mcnemar_p_value": 0.001})}
    )
    with pytest.raises(ValidationError, match="mcnemar_p_value"):
        render_scorecard_markdown(forged_paired)
