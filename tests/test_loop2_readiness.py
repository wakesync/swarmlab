"""Offline tests for scripts/check_loop2_readiness.py. HTTP goes only to loopback stubs."""

import importlib.util
import json
import shutil
import sys
import threading
import time
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
MODEL = "deepseek-v4.1-flash"
CPU = "cpu-perf-regression-v1"
OSS = "oss-ticket-pack-v1"
TOKEN = "t" * 32
Row = dict[str, Any]


def _load() -> Any:
    name = "swarmlab_test_check_loop2_readiness"
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "scripts" / "check_loop2_readiness.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    path, bytecode = sys.path[:], sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path[:], sys.dont_write_bytecode = path, bytecode
    return module


mod = _load()


class Stub:
    """One loopback server that plays both the router and the Witness worker."""

    def __init__(self) -> None:
        self.request_id: str | None = "swr-" + "a" * 32
        self.probe_status = 404
        self.pool: Row = {"flash": {"upstream_model": MODEL}}
        self.worker: Row = dict(
            ok=True, jailed_verify=True, draining=False, verify_slots=2, daemon_id="d1"
        )
        self.seen: list[tuple[str, str, str | None]] = []
        stub = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                pass

            def reply(self, code: int, body: object, request_id: str | None = None) -> None:
                data = json.dumps(body).encode()
                self.send_response(code)
                self.send_header("Content-Length", str(len(data)))
                if request_id:
                    self.send_header("X-Swarmlab-Request-Id", request_id)
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self) -> None:
                stub.seen.append(("GET", self.path, self.headers.get("Authorization")))
                if self.path == "/health":
                    self.reply(200, {"oss_backends": stub.pool})
                elif self.headers.get("X-Swarmlab-Worker-Token") != TOKEN:
                    self.reply(401, {"error": "unauthorized"})
                else:
                    self.reply(200, stub.worker)

            def do_POST(self) -> None:
                stub.seen.append(("POST", self.path, self.headers.get("Authorization")))
                self.reply(stub.probe_status, {"error": "not found"}, stub.request_id)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"


@pytest.fixture
def stub() -> Iterator[Stub]:
    value = Stub()
    thread = threading.Thread(target=value.server.serve_forever, args=(0.01,), daemon=True)
    thread.start()
    yield value
    value.server.shutdown()
    value.server.server_close()
    thread.join()


@pytest.fixture(autouse=True)
def environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Stand in for bubblewrap, which CI hosts may lack or forbid."""
    _bwrap(tmp_path, monkeypatch, "echo ready")
    monkeypatch.setenv("SWARMLAB_WORKER_TOKEN", TOKEN)


def _bwrap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, body: str) -> None:
    fake = tmp_path / "bwrap"
    fake.write_text(f"#!/bin/sh\n{body}\n")
    fake.chmod(0o755)
    monkeypatch.setattr(mod, "BWRAP", fake)


def backend(**changes: object) -> Row:
    return {
        "base_url": "http://127.0.0.1:18001/v1",
        "upstream_model": MODEL,
        "rights_class": "open_weight_oss",
        **changes,
    }


def write_config(tmp_path: Path, backends: object, **extra: object) -> Path:
    path = tmp_path / "oss_backends.json"
    path.write_text(json.dumps({"backends": backends, **extra}))
    return path


def event(**changes: object) -> Row:
    row: Row = dict(
        ts=time.time(),
        backend="oss-flash",
        http=200,
        request_id="swr-" + "b" * 32,
        attempt_id="attempt-1",
        provider="oss",
        served_model=MODEL,
        provider_model=MODEL,
        provider_model_verified=True,
        rights_class="open_weight_oss",
    )
    row.update(changes)
    return {key: value for key, value in row.items() if value is not None}


def write_events(tmp_path: Path, *events: Row) -> Path:
    folder = tmp_path / "router"
    folder.mkdir(exist_ok=True)
    (folder / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    return folder


def run(capsys: pytest.CaptureFixture[str], *args: object) -> tuple[int, Row, str]:
    code = mod.main([*map(str, args), "--json"])
    captured = capsys.readouterr()
    return code, json.loads(captured.out), captured.err


def details(report: Row) -> dict[str, str]:
    return {check["id"]: check["detail"] for check in report["checks"]}


def copy_packs(tmp_path: Path) -> Path:
    for pack in (CPU, OSS):
        shutil.copytree(
            ROOT / "problems" / pack,
            tmp_path / "repo/problems" / pack,
            ignore=shutil.ignore_patterns("__pycache__"),
        )
    return tmp_path / "repo"


@pytest.mark.slow
def test_all_green_is_go_with_the_documented_schema(
    tmp_path: Path, stub: Stub, capsys: pytest.CaptureFixture[str]
) -> None:
    code, report, checklist = run(
        capsys,
        "--oss-backends-config",
        write_config(tmp_path, {"flash": backend()}, tiers={"tier:oss-fast": ["oss:flash"]}),
        "--router-url",
        stub.url,
        "--router-events-dir",
        write_events(tmp_path, event()),
        "--witness-url",
        stub.url,
    )
    assert code == 0, checklist
    assert set(report) == {
        "kind",
        "verdict",
        "checks",
        "failing",
        "not_requested",
        "witness_mode",
        "warnings",
    }
    assert report["kind"] == "swarmlab.loop2_readiness.v1"
    assert (report["verdict"], report["witness_mode"]) == ("GO", "firecracker")
    assert report["failing"] == report["not_requested"] == []
    assert all(set(c) == {"id", "status", "detail"} for c in report["checks"])
    assert {c["status"] for c in report["checks"]} == {"GREEN"}
    assert {c["id"] for c in report["checks"]} >= {
        f"packs.lock.{CPU}",
        f"packs.lock.{OSS}",
        "packs.splits",
        "oss_backends.config",
        "oss_backends.rights",
        "router.live_request_id",
        "router.live_pool",
        "router.event_request_id",
        "router.event_provenance",
        "witness.firecracker",
    }
    assert checklist.startswith("Loop 2 readiness: GO\n")
    # The router probe carries no credential and never names the completion path.
    assert [s for s in stub.seen if s[0] == "POST"] == [("POST", mod.PROBE_PATH, None)]
    assert TOKEN not in json.dumps(report) + checklist


def test_offline_go_names_what_was_not_checked_and_never_calls_bwrap_production(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = write_config(tmp_path, {"flash": backend()})
    code, report, _ = run(capsys, "--oss-backends-config", config)
    assert code == 0
    assert report["witness_mode"] == "bwrap-dev"
    assert "not production-ready" in report["warnings"][0]
    assert len(report["not_requested"]) == 4
    assert mod.main(["--oss-backends-config", str(config)]) == 0
    text = capsys.readouterr().out
    assert "[NOT CHECKED] router.event_provenance" in text
    assert "not production-ready" in text


def test_missing_config_is_no_go(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    expected = ["oss_backends.config", "oss_backends.rights"]
    code, report, checklist = run(capsys)
    assert (code, report["verdict"], report["failing"]) == (1, "NO-GO", expected)
    assert "Failing: oss_backends.config, oss_backends.rights" in checklist
    code, report, _ = run(capsys, "--oss-backends-config", tmp_path / "absent.json")
    assert (code, report["failing"]) == (1, expected)


@pytest.mark.parametrize(
    "backends",
    [
        {},
        [],
        None,
        {"flash": "x"},
        {"bad name": backend()},
        {"flash": backend(enabled=False)},
        {"flash": backend(inflight=0)},
        {"flash": backend(enabled="yes")},
    ],
)
def test_no_enabled_backend_is_no_go(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], backends: object
) -> None:
    code, report, _ = run(capsys, "--oss-backends-config", write_config(tmp_path, backends))
    assert code == 1
    assert "oss_backends.config" in report["failing"]


@pytest.mark.parametrize(
    ("bad", "reason"),
    [
        (backend(upstream_model="claude-opus-5-6"), "closed or frontier"),
        (backend(upstream_model="gpt-6.3-astra"), "closed or frontier"),
        # The router ignores this flag, so a disabled entry still counts.
        (backend(upstream_model="gemini-4-neon", enabled=False), "closed or frontier"),
        (backend(upstream_model="mystery-7b"), "unknown model"),
        (backend(upstream_model=None), "unknown model"),
        (backend(rights_class=None), "rights_class is not open_weight_oss"),
    ],
)
def test_one_bad_backend_contaminates_the_pool(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], bad: Row, reason: str
) -> None:
    config = write_config(tmp_path, {"flash": backend(), "extra": bad})
    code, report, _ = run(capsys, "--oss-backends-config", config)
    assert (code, report["failing"]) == (1, ["oss_backends.rights"])
    assert f"extra: {reason}" in details(report)["oss_backends.rights"]


def test_closed_target_in_an_open_tier_is_no_go(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    tiers = {"tier:oss-fast": ["oss:flash", "pool-claude-opus-5-6"]}
    config = write_config(tmp_path, {"flash": backend()}, tiers=tiers)
    code, report, _ = run(capsys, "--oss-backends-config", config)
    assert code == 1
    assert "tier:oss-fast" in details(report)["oss_backends.config"]


@pytest.mark.parametrize("where", ["file", "parent"])
def test_symlinked_config_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], where: str
) -> None:
    real = tmp_path / "real"
    real.mkdir()
    config = write_config(real, {"flash": backend()})
    link = tmp_path / "link"
    link.symlink_to(config if where == "file" else real)
    path = link if where == "file" else link / config.name
    code, report, _ = run(capsys, "--oss-backends-config", path)
    assert code == 1
    assert "symlink" in details(report)["oss_backends.config"]


def test_duplicate_config_keys_are_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "oss_backends.json"
    entry = json.dumps({"flash": backend()})
    path.write_text(f'{{"backends": {{}}, "backends": {entry}}}')
    code, report, _ = run(capsys, "--oss-backends-config", path)
    assert code == 1 and "oss_backends.config" in report["failing"]


@pytest.mark.slow
@pytest.mark.parametrize(
    ("request_id", "status"), [(None, 404), ("chatcmpl-1", 404), ("swr-" + "a" * 32, 200)]
)
def test_router_without_minted_ids_is_no_go(
    tmp_path: Path,
    stub: Stub,
    capsys: pytest.CaptureFixture[str],
    request_id: str | None,
    status: int,
) -> None:
    stub.request_id, stub.probe_status = request_id, status
    code, report, _ = run(
        capsys,
        "--oss-backends-config",
        write_config(tmp_path, {"flash": backend()}),
        "--router-url",
        stub.url,
        "--router-events-dir",
        write_events(tmp_path, event()),
    )
    assert (code, report["failing"]) == (1, ["router.live_request_id"])


@pytest.mark.slow
@pytest.mark.parametrize(
    "pool",
    [
        {},
        {"flash": {"upstream_model": "claude-opus-5-6"}},
        {"flash": {"upstream_model": "qwen3.6"}},
        {"other": {"upstream_model": MODEL}},
        {"flash": 1},
    ],
)
def test_running_pool_must_be_open_and_match_the_config(
    tmp_path: Path, stub: Stub, capsys: pytest.CaptureFixture[str], pool: Row
) -> None:
    stub.pool = pool
    config = write_config(tmp_path, {"flash": backend()})
    folder = write_events(tmp_path, event())
    args = ("--oss-backends-config", config, "--router-url", stub.url)
    code, report, _ = run(capsys, *args, "--router-events-dir", folder)
    assert (code, report["failing"]) == (1, ["router.live_pool"])


@pytest.mark.slow
def test_router_url_alone_cannot_prove_provenance(
    tmp_path: Path, stub: Stub, capsys: pytest.CaptureFixture[str]
) -> None:
    config = write_config(tmp_path, {"flash": backend()})
    code, report, _ = run(capsys, "--oss-backends-config", config, "--router-url", stub.url)
    assert (code, report["failing"]) == (1, ["router.event_provenance"])


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        (dict(request_id=None), "swr-"),
        (dict(request_id="chatcmpl-123"), "swr-"),
        (dict(provider_model_verified=False), "provider_model_verified"),
        (dict(provider_model_verified=1), "provider_model_verified"),
        (dict(rights_class="unverified_quarantined"), "amber"),
        (dict(provider_model="claude-opus-5-6"), "red"),
        (dict(attempt_id=None), "no attempt_id"),
        (dict(served_model="qwen3.6", provider_model="qwen3.6"), "differs from the config"),
        (dict(ts=1.0), "too old"),
        (dict(ts=time.time() + 86400), "future"),
        (dict(ts=None), "timestamp"),
        (dict(http=502), "no successful OSS event"),
        (dict(http=True), "no successful OSS event"),
        (dict(backend="pool-anthropic"), "no successful OSS event"),
    ],
)
def test_event_log_without_green_provenance_is_no_go(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], changes: Row, reason: str
) -> None:
    config = write_config(tmp_path, {"flash": backend()})
    folder = write_events(tmp_path, event(), event(**changes))
    if "no successful" in reason:
        folder = write_events(tmp_path, event(**changes))
    code, report, _ = run(capsys, "--oss-backends-config", config, "--router-events-dir", folder)
    assert code == 1
    assert "router.event_provenance" in report["failing"]
    assert reason in details(report)["router.event_provenance"]


def test_event_log_is_judged_by_its_newest_lines(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = write_config(tmp_path, {"flash": backend()})
    old = event(request_id=None, attempt_id=None)
    args = ("--oss-backends-config", config, "--router-events-dir")
    # Lines from before the router upgrade do not block.
    assert run(capsys, *args, write_events(tmp_path, old, event()))[0] == 0
    # A rollback does, even when the newest line is for another backend.
    rolled_back = write_events(tmp_path, event(), dict(old, backend="pool-openai"))
    code, report, _ = run(capsys, *args, rolled_back)
    assert (code, report["failing"]) == (1, ["router.event_request_id"])


@pytest.mark.parametrize("fault", ["empty", "missing", "torn", "symlink"])
def test_unusable_event_log_is_no_go(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], fault: str
) -> None:
    folder = write_events(tmp_path, event())
    log = folder / "events.jsonl"
    if fault == "empty":
        log.write_text("")
    elif fault == "torn":
        log.write_text(log.read_text() + '{"ts": 1')
    else:
        log.rename(tmp_path / "moved.jsonl")
        if fault == "symlink":
            log.symlink_to(tmp_path / "moved.jsonl")
    config = write_config(tmp_path, {"flash": backend()})
    code, report, _ = run(capsys, "--oss-backends-config", config, "--router-events-dir", folder)
    assert code == 1
    assert report["failing"] == ["router.event_request_id", "router.event_provenance"]


@pytest.mark.parametrize("pack", [CPU, OSS])
def test_pack_tamper_is_no_go(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], pack: str
) -> None:
    root = copy_packs(tmp_path)
    config = write_config(tmp_path, {"flash": backend()})
    args = ("--root", root, "--oss-backends-config", config)
    assert run(capsys, *args)[0] == 0
    name = "postings/target.py" if pack == CPU else "query/query.py.txt"
    target = root / "problems" / pack / name
    target.write_text(target.read_text() + "# changed\n")
    code, report, _ = run(capsys, *args)
    assert (code, report["failing"]) == (1, [f"packs.lock.{pack}"])
    shutil.rmtree(root / "problems" / pack)
    code, report, _ = run(capsys, *args)
    assert (code, report["failing"]) == (1, [f"packs.lock.{pack}", "packs.splits"])


def test_unregistered_packs_are_no_go(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    root = copy_packs(tmp_path)
    (root / "problems/surprise").mkdir()
    config = write_config(tmp_path, {"flash": backend()})
    code, report, _ = run(capsys, "--root", root, "--oss-backends-config", config)
    assert (code, report["failing"]) == (1, ["packs.lock.other"])


def test_present_optional_pack_is_checked(tmp_path: Path) -> None:
    root = copy_packs(tmp_path)
    assert mod._gym_packs(root) == [CPU, OSS]
    (root / "problems/algo-opt-pack-v1").symlink_to(tmp_path / "nowhere")
    assert mod._gym_packs(root) == [CPU, OSS, "algo-opt-pack-v1"]
    report = mod.Report()
    mod.check_packs(report, root)
    assert "packs.lock.algo-opt-pack-v1" in report.failing


@pytest.mark.parametrize(
    ("fault", "reason"),
    [
        ("content", "content leakage"),
        ("flag", "never_train disagree"),
        ("duplicate", "duplicate task"),
        ("one_split", "both train and held-out"),
    ],
)
def test_split_faults(tmp_path: Path, fault: str, reason: str) -> None:
    root = copy_packs(tmp_path)
    pack = root / "problems" / CPU
    manifest = json.loads((pack / "manifest.json").read_text())
    tasks = manifest["tasks"]
    if fault == "content":
        shutil.copy(pack / "postings/target.py", pack / "nearest/target.py")
    elif fault == "flag":
        tasks[0]["never_train"] = True
    elif fault == "duplicate":
        tasks.append(tasks[0])
    else:
        manifest["tasks"] = [t for t in tasks if t["split"] == "train"]
    (pack / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match=reason):
        mod.check_splits(root, [CPU, OSS])


UNSAFE_URLS = [
    "",
    "http://example.com",
    "https://example.com",
    "http://localhost:1",
    "http://10.0.0.1:1",
    "http://127.0.0.1.example.com",
    "http://user:pw@127.0.0.1:1",
    "http://127.0.0.1:1\r\nX-Injected: 1",
    "http://127.0.0.1\t:1",
    "http://127.0.0.1:1/ ",
    "http://127.0.0.1:1/?q=1",
    "http://127.0.0.1:1/#x",
    "http://127.0.0.1:1/path",
    "http://127.0.0.1:99999",
    "http://127.0.0.1:0",
    "http://[::1",
    "ftp://127.0.0.1",
    "file:///etc/passwd",
    "127.0.0.1:1",
]


@pytest.mark.parametrize("url", UNSAFE_URLS)
def test_unsafe_urls_are_refused_before_any_connection(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, url: str
) -> None:
    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("connection attempted")

    monkeypatch.setattr(mod.http.client, "HTTPConnection", refuse)
    monkeypatch.setattr(mod.http.client, "HTTPSConnection", refuse)
    config = write_config(tmp_path, {"flash": backend()})
    code, report, _ = run(
        capsys,
        "--oss-backends-config",
        config,
        f"--router-url={url}",
        f"--witness-url={url}",
        "--router-events-dir",
        write_events(tmp_path, event()),
    )
    failing = ["router.live_request_id", "router.live_pool", "witness.firecracker"]
    assert (code, report["failing"]) == (1, failing)
    assert all("unsafe URL" in details(report)[check_id] for check_id in failing)


def test_loopback_urls_are_accepted() -> None:
    assert mod.loopback_endpoint("http://127.0.0.1:18900/") == ("http", "127.0.0.1", 18900)
    assert mod.loopback_endpoint("https://[::1]") == ("https", "::1", None)


@pytest.mark.slow
@pytest.mark.parametrize(
    "changes",
    [
        dict(ok=False),
        dict(ok=1),
        dict(jailed_verify=False),
        dict(draining=True),
        dict(verify_slots=0),
        dict(daemon_id=""),
    ],
)
def test_unready_witness_is_no_go_without_fallback(stub: Stub, changes: Row) -> None:
    stub.worker.update(changes)
    report = mod.Report()
    mod.check_witness(report, stub.url)
    assert report.failing == ["witness.firecracker"]
    assert report.witness_mode is None


@pytest.mark.slow
def test_witness_needs_its_token(stub: Stub, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SWARMLAB_WORKER_TOKEN")
    with pytest.raises(ValueError, match="HTTP 401"):
        mod.check_firecracker(stub.url)


def test_broken_bubblewrap_is_no_go(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _bwrap(tmp_path, monkeypatch, "echo 'no user namespaces' >&2; exit 1")
    with pytest.raises(ValueError, match="no user namespaces"):
        mod.check_bwrap()
    monkeypatch.setattr(mod, "BWRAP", tmp_path / "absent")
    with pytest.raises(ValueError, match="missing"):
        mod.check_bwrap()


def test_unexpected_exceptions_are_no_go() -> None:
    def crash() -> str:
        raise RuntimeError("boom\nsecond line")

    report = mod.Report()
    assert report.go is False
    report.run("x", crash)
    assert report.failing == ["x"]
    assert report.checks[0].detail == "RuntimeError: boom second line"
