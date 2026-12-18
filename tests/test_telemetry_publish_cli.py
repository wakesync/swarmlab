import json
from pathlib import Path

import pytest

from swarmlab.cli import main
from swarmlab.telemetry.r2_publisher import IMMUTABLE_CACHE_CONTROL, MANIFEST_CACHE_CONTROL
from test_telemetry import _config, _RecordingTransport
from test_trace_bundle import release


@pytest.mark.parametrize("command", ["traces", "telemetry"])
def test_publish(
    tmp_path: Path,
    command: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root = release(tmp_path)
    extra: list[str] = []
    last = "bundle_manifest.json"
    if command == "telemetry":
        root = root / "dvr"
        extra = ["--run-id", "run-1"]
        last = "manifest.json"
    transport = _RecordingTransport()
    monkeypatch.setattr("swarmlab.telemetry.r2_publisher.UrllibTransport", lambda: transport)
    config = _config()
    args = [
        command,
        "publish",
        "--bundle",
        str(root),
        "--endpoint",
        config.endpoint,
        "--bucket",
        config.bucket,
        "--prefix",
        "demo",
        *extra,
    ]
    assert main([*args, "--dry-run"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert not transport.calls
    monkeypatch.setenv("SWARMLAB_R2_ACCESS_KEY_ID", config.access_key_id)
    monkeypatch.setenv("SWARMLAB_R2_SECRET_ACCESS_KEY", config.secret_access_key)
    assert main(args) == 0
    assert config.secret_access_key not in capsys.readouterr().out
    assert plan["keys"] == [
        url.split("/" + config.bucket + "/")[1] for _, url, _, _ in transport.calls
    ]
    assert plan["keys"][-1].endswith("/" + last)
    if command == "traces":
        assert plan["keys"][-3].endswith("/README.md")
        assert plan["keys"][-2].endswith("/manifest.json")
    assert transport.calls[-1][2]["cache-control"] == MANIFEST_CACHE_CONTROL
    assert transport.calls[0][2]["cache-control"] == IMMUTABLE_CACHE_CONTROL
    transport.calls.clear()
    if command == "traces":
        assert plan["manifest_sha256"] in plan["keys"][0]
        transport.fail_on = "/README.md"
        assert main(args) != 0
        err = capsys.readouterr().err
        assert "transport" in err and config.secret_access_key not in err
        assert len(transport.calls) > 1 and not any(
            url.endswith(last) for _, url, _, _ in transport.calls
        )
        transport.calls.clear()
    next(root.rglob(last)).write_bytes(b"{}")
    assert main(args) != 0
    assert not transport.calls
