import json
import os
import sys
import traceback
from dataclasses import replace
from decimal import Decimal
from importlib import import_module
from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
try:
    sc: Any = import_module("stress_combined")
finally:
    sys.path.pop(0)


def test_combined(tmp_path: Path) -> None:
    path = tmp_path / "receipt"
    assert sc.main(["--output", str(path)]) == 0
    receipt = json.loads(path.read_bytes())
    assert sc.canonical(receipt) == path.read_bytes()
    assert receipt["passed"] and receipt["simulated"] and not receipt["ready_1000"]
    assert not any(receipt[k] for k in ("allow_live", "max_live_usd", "max_live_requests"))
    assert [s["resident"] for s in receipt["stages"]] == [50, 150, 300]
    for stage, control in zip(receipt["stages"], receipt["controls"], strict=True):
        assert len(stage["run"]) == len(stage["cleanup"]) == 6
        assert control["passed"] and not control["warmed_peaks"]
        assert control["completed"] == stage["resident"] == sum(control["histogram_ms"])
        assert [control[k + "_status"] for k in ("pending", "conflict", "evicted")] == [
            425,
            409,
            410,
        ]
        assert not control["extra_calls"] and not control["double_charged"]


@pytest.mark.parametrize(
    ("phase", "key", "value"),
    [
        ("run", "p95_ms", 2001),
        ("run", "quarantined", 1),
        ("cleanup", "quarantined", 1),
        ("cleanup", "jails", 1),
        ("cleanup", "cgroups", 1),
    ],
)
def test_single_node(phase: str, key: str, value: int) -> None:
    simulate = sc.sb.simulate

    def inject(request: dict[str, Any]) -> Any:
        rows = simulate(request)
        if request["phase"] == phase:
            rows[2][key] = value
        return rows

    with patch.object(sc.sb, "simulate", inject):
        receipt = sc.soak()
    assert not receipt["passed"] and len(receipt["stages"]) == 1
    assert receipt["stages"][0][phase][2][key] == value


def test_timeout() -> None:
    with patch.object(sc.gw, "offline_control", side_effect=TimeoutError(3000)):
        receipt = sc.soak()
    assert not receipt["passed"] and len(receipt["stages"]) == 1
    assert receipt["controls"][0]["censored_ms"] == [3000]
    assert len(receipt["stages"][0]["cleanup"]) == 6


@pytest.mark.parametrize(
    "bad",
    [
        dict(warmed_peaks=[100, 105]),
        dict(warmed_peaks=[100, 104, 108]),
        dict(warmed_peaks=[100, 300, 301]),
        dict(warmed_peaks=[True]),
        dict(warmed_peaks=[0]),
        dict(warmed_peaks=[1.0]),
        dict(target=0),
        dict(p95_upper_ms=0),
        dict(rss_delta=(2 << 30) + 1),
        dict(extra_calls=1),
        dict(leaked_permits=1),
        dict(double_charged=1),
        dict(p95_upper_ms=101),
        dict(fd_after=106),
        dict(evicted_status=200),
    ],
)
def test_axis_gate(bad: dict[str, Any]) -> None:
    result = sc.Control(
        1,
        completed=1,
        pending_status=425,
        conflict_status=409,
        evicted_status=410,
        oracle_passed=True,
        fd_before=100,
        fd_after=105,
        histogram_ms=[1, 0, 0, 0, 0, 0],
        p95_upper_ms=1,
        warmed_peaks=[100, 104],
    )
    assert result.passed()
    for key, value in bad.items():
        setattr(result, key, value)
    with patch.object(sc, "control", return_value=result):
        assert not sc.soak()["passed"]


def test_graduation() -> None:
    first = sc.Evidence(1000, 21600, True, False, True, "first")
    second = sc.Evidence(1000, 86400, True, False, True, "second")
    assert sc.graduate(first, second)
    assert not sc.graduate(first) and not sc.graduate(second, second)
    for bad in (
        object(),
        replace(second, run_id="first "),
        replace(second, run_id=" other"),
        replace(second, run_id=1),
        replace(second, sessions=1000.0),
        sc.Evidence(1000, 21599, True, False, True, "other"),
        sc.Evidence(1000, 86400, False, False, True, "other"),
        sc.Evidence(1000, 86400, True, True, True, "other"),
        sc.Evidence(300, 86400, True, False, True, "second"),
    ):
        assert not sc.graduate(bad, second) and not sc.graduate(first, bad)
    assert not sc.graduate(first, sc.Evidence(1000, 86399, True, False, True, "other"))


@pytest.mark.parametrize(
    "args",
    [
        ["--allow-live"],
        ["--max-live-usd", "5"],
        ["--max-live-requests", "1"],
        ["--approval-receipt", "missing"],
        [
            "--allow-live",
            "--max-live-usd",
            "5",
            "--max-live-requests",
            "1",
            "--approval-receipt",
            "missing",
        ],
    ],
)
def test_cli_closed(args: list[str]) -> None:
    with pytest.raises(SystemExit):
        sc.main(args)


def campaign(path: Path, *, price: bool = True, quota: bool = True, **kwargs: Any) -> Any:
    gw = sc.gw
    policy = gw.LiveInterlockPolicy(
        live_enabled=True,
        authorization_ref="authorized",
        budget_cap_usd=Decimal(1),
        max_calls_per_provider=1,
        pricing={("openai", "control"): gw.ModelPrice(Decimal(5), Decimal(15))} if price else {},
        quotas={
            "openai": gw.ProviderQuota(
                approved_rpm=100,
                approved_tpm=100000,
                documented_remaining_rpm=200,
                documented_remaining_tpm=200000,
                documented_remaining_daily_calls=2000,
                seat_count=1,
            )
        }
        if quota
        else {},
        target_models=(("openai", "control"),),
    )
    opts: dict[str, Any] = dict(
        allow_live=True, max_live_usd=Decimal(1), max_live_requests=1, approval_receipt=path
    )
    policy = replace(policy, **kwargs.pop("overrides", {}))
    return sc.Campaign(policy, **(opts | kwargs))


@pytest.fixture
def approval(tmp_path: Path) -> Path:
    path = tmp_path / "approval"
    path.write_text(
        json.dumps(
            dict(
                authorization_ref="authorized",
                automation=True,
                provider="openai",
                model="control",
                seat_id="seat",
                max_live_usd=1,
                max_live_requests=1,
            )
        )
    )
    return path


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(allow_live=False),
        dict(max_live_usd=True),
        dict(max_live_usd=1.0),
        dict(max_live_requests=True),
        dict(approval_receipt="file"),
        dict(max_live_usd=Decimal(0)),
        dict(max_live_usd=Decimal(6)),
        dict(max_live_requests=0),
        dict(max_live_requests=301),
        dict(approval_receipt=None),
        dict(price=False),
        dict(quota=False),
    ],
)
def test_policy(approval: Path, kwargs: dict[str, Any]) -> None:
    with pytest.raises((ValueError, sc.gw.LiveInterlockError)):
        campaign(approval, **kwargs)


@pytest.mark.parametrize("status,usage", [(401, 1), (403, 1), (200, None), (200, 1)])
def test_no_retries(approval: Path, status: int, usage: int | None) -> None:
    guard = campaign(approval)

    def response() -> tuple[int, int | None, int]:
        assert guard.remaining == 1000000 - 7040
        return status, usage, 1

    send = Mock(side_effect=response)
    if status == 200 and usage:
        guard.dispatch(send)
    else:
        with pytest.raises((ValueError, sc.gw.LiveInterlockError)):
            guard.dispatch(send)
    with pytest.raises((ValueError, sc.gw.LiveInterlockError)):
        guard.dispatch(send)
    send.assert_called_once()


@pytest.mark.parametrize(
    "canary",
    [
        "127.0.0.1",
        "::1",
        "robot-swarm-2",
        "worker.internal",
        "/".join(("", "home", "user", "key")),
        "sk-secret-test",
        "ssh-ed25519 AAAA",
        "daemon-123",
    ],
)
def test_no_leak(tmp_path: Path, canary: str, capsys: pytest.CaptureFixture[str]) -> None:
    for payload in ({"stages": [{"target": canary}]}, {canary: 1}):
        with pytest.raises(ValueError, match=r"^unsafe receipt$"):
            sc.write_receipt(tmp_path / "receipt", payload)
    assert not list(tmp_path.iterdir()) and capsys.readouterr() == ("", "")


def test_exhausted_before_dispatch(approval: Path) -> None:
    guard = campaign(approval)
    guard.remaining = 7039
    send = Mock()
    with pytest.raises(ValueError, match="budget exhausted"):
        guard.dispatch(send)
    send.assert_not_called()


@pytest.mark.parametrize("body", ["{}", "[]", '{"automation":true,"automation":false}'])
def test_invalid_approval(approval: Path, body: str) -> None:
    approval.write_text(body)
    with pytest.raises(ValueError):
        campaign(approval)


def test_public_gate_precedes_open(tmp_path: Path) -> None:
    path = tmp_path / "receipt"
    with (
        patch.object(sc, "assert_public_safe", side_effect=ValueError("private")),
        pytest.raises(ValueError, match=r"^unsafe receipt$"),
    ):
        sc.write_receipt(path, {"passed": True})
    assert not path.exists()


@pytest.mark.parametrize(
    "kind",
    [
        "leaf",
        "parent",
        "fifo",
        "missing",
        "oversize",
        "duplicate",
        "NaN",
        "Infinity",
        "utf8",
        "json",
    ],
)
def test_approval_boundary(approval: Path, kind: str) -> None:
    path = approval.parent / "private-canary"
    body = approval.read_bytes()
    if kind == "leaf":
        path.symlink_to(approval)
    elif kind == "parent":
        path.symlink_to(approval.parent)
        path = path / approval.name
    elif kind == "fifo":
        os.mkfifo(path)
    elif kind == "oversize":
        path.write_bytes(body + b" " * sc.MAX_APPROVAL_BYTES)
    elif kind == "duplicate":
        path.write_bytes(b'{"automation":true,' + body[1:])
    elif kind == "utf8":
        path.write_bytes(b"private-canary\xff")
    elif kind == "json":
        path.write_text("private-canary")
    elif kind != "missing":
        path.write_text(kind)
    with pytest.raises(ValueError, match=r"^invalid approval$") as err:
        campaign(path)
    assert err.value.__context__ is None
    assert "private-canary" not in repr(err.value) + "".join(traceback.format_exception(err.value))


@pytest.mark.parametrize(
    "key,value",
    [
        ("budget_cap_usd", 1.0),
        ("max_calls_per_provider", True),
        ("retries", False),
        ("max_input_tokens", 1024.0),
        ("max_output_tokens", 128.0),
        ("max_inflight_per_seat", True),
    ],
)
def test_policy_types(approval: Path, key: str, value: object) -> None:
    with pytest.raises(ValueError, match="live disabled"):
        campaign(approval, overrides={key: value})


@pytest.mark.parametrize("status", [True, 200.0])
def test_status_type(approval: Path, status: float) -> None:
    guard = campaign(approval)
    with pytest.raises((ValueError, sc.gw.LiveInterlockError)):
        guard.dispatch(lambda: (status, 1, 1))
    assert guard.stopped


def test_publish(tmp_path: Path) -> None:
    path = tmp_path / "out"
    alias = tmp_path / "alias"
    alias.symlink_to(tmp_path)
    with pytest.raises(OSError):
        sc.write_receipt(alias / "out", {})
    with patch.object(sc.sb, "LIMIT", 1), pytest.raises(ValueError):
        sc.write_receipt(path, {})
    with patch.object(os, "fsync", side_effect=OSError), pytest.raises(OSError):
        sc.write_receipt(path, {})
    assert list(tmp_path.iterdir()) == [alias]
    with patch.object(os, "fsync", wraps=os.fsync) as sync:
        sc.write_receipt(path, {})
        assert sync.call_count == 2
    assert path.stat().st_mode & 0o777 == 0o600
    with pytest.raises(FileExistsError):
        sc.write_receipt(path, {"passed": True})
    assert path.read_bytes() == b"{}" and set(tmp_path.iterdir()) == {alias, path}


def test_decimal_error(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as err:
        sc.main(["--max-live-usd", "private-canary"])
    text = capsys.readouterr().err
    assert (
        err.value.code == 2
        and "invalid decimal" in text
        and "private-canary" not in text
        and "Traceback" not in text
    )


@pytest.mark.parametrize("ms", [True, -1, float("nan"), float("inf")])
def test_observe(ms: float) -> None:
    with patch.object(sc.gw, "offline_control", return_value={}) as probe:
        sc.control(1, 0)
    observe = probe.call_args.args[2]
    with pytest.raises(ValueError):
        observe(ms)


def test_limits() -> None:
    with pytest.raises(ValueError):
        sc.soak(True)
    for clients, seconds in [(True, 0), (1.0, 0), (0, 0), (1, True)]:
        with pytest.raises(ValueError):
            sc.gw.offline_control(clients, seconds, Mock())
    with (
        patch.object(sc.gw, "InferenceGatewayConfig", side_effect=ValueError) as config,
        pytest.raises(ValueError),
    ):
        sc.gw.offline_control(1200, 0, Mock())
    assert config.call_args.kwargs["max_tracked_slots"] == 1232


def test_canonical_types() -> None:
    class Key(str):
        pass

    for value in ([1], 1, {"controls": [{Key("passed"): True}]}):
        with pytest.raises(ValueError):
            sc.canonical(value)


def test_bounded_control_records() -> None:
    module = sc.gw._load_mock_upstream_module()
    server = module.MockPoolUpstreamServer
    instances: list[Any] = []

    def bounded(config: Any, **kwargs: Any) -> Any:
        assert kwargs.pop("max_request_records") == 1024
        mock = server(config, max_request_records=2, **kwargs)
        instances.append(mock)
        return mock

    with patch.object(module, "MockPoolUpstreamServer", bounded):
        result = sc.gw.offline_control(4, 0, Mock())
    mock = instances[0]
    assert result["oracle_passed"] and not result["extra_calls"] and not result["double_charged"]
    assert len(mock.records()) == 2
    assert mock.request_count == mock.billed_requests == 17 + 4 + 4  # probe, oracle, clients
    assert mock.total_prompt_tokens == mock.request_count * mock.config.prompt_tokens
    assert mock.total_completion_tokens == mock.request_count * mock.config.completion_tokens
    assert mock.total_tokens == mock.total_prompt_tokens + mock.total_completion_tokens


def test_gateway_599() -> None:
    send = sc.gw.send_gateway_turn

    def timeout(*args: Any, **kwargs: Any) -> Any:
        return replace(send(*args, **kwargs), status_code=599, latency_ms=3210.5)

    with patch.object(sc.gw, "send_gateway_turn", timeout):
        receipt = sc.soak()
    assert not receipt["passed"] and len(receipt["stages"]) == 1
    assert receipt["controls"][0]["censored_ms"] == [3210]
    assert len(receipt["stages"][0]["cleanup"]) == 6


@pytest.mark.parametrize(
    ("flag", "value"),
    [
        ("--seconds", "private-canary"),
        ("--seconds", "nan"),
        ("--seconds", "-1"),
        ("--max-live-requests", "private-canary"),
    ],
)
def test_invalid_numbers(flag: str, value: str, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as err:
        sc.main([flag, value])
    assert err.value.code == 2 and "private-canary" not in capsys.readouterr().err


def test_existing_output_preflight(tmp_path: Path) -> None:
    path = tmp_path / "receipt"
    path.touch()
    with patch.object(sc, "soak") as soak, pytest.raises(SystemExit) as err:
        sc.main(["--output", str(path)])
    assert err.value.code == 2
    soak.assert_not_called()
