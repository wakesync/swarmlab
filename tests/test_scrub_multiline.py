"""Focused regressions for multiline secret scrubbing across harness, telemetry, and trace publish.

Every credential in this file is synthetic and assembled at runtime so static
hygiene checks never see secret-shaped literals.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import random
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import pytest

from swarmlab.cli import _datasets, main
from swarmlab.contracts import (
    LedgerStore,
    ToolStep,
    Verdict,
    canonical_json_bytes,
    canonical_sha256,
    compute_receipt_id,
    compute_trajectory_id,
)
from swarmlab.contracts._scrub_multiline import scrub_credential_assignments, scrub_json_text
from swarmlab.harness.scrub import scrub_text, scrub_trajectory
from swarmlab.harness.trajectories import build_trajectory, prompt_sha256
from swarmlab.telemetry import (
    DetailLevel,
    EventKind,
    TelemetryStore,
    build_event,
    event_leak_count,
    find_leaks,
    project_event_for_export,
    scrub_telemetry_text,
)
from swarmlab.telemetry.trace_bundle import INDEX, build_trace, verify_trace
from test_contracts_ledger import _attempt, _problem, _receipt, _trajectory
from test_telemetry import _config, _RecordingTransport

_KEY = "sk" + "-proj-SYNTHETIC0123456789"
_GH = "gh" + "p_SYNTHETIC0123456789"
_HEAD = "SYNTHETIC_HEAD_777"
_TAIL = "SYNTHETIC_TAIL_SECRET_LEAK_999"
_FIXTURE_SECRET = "s9Km2Pq7" + "Vx4Ln8Rz"
_PEM_BEGIN = "-----BEGIN " + "RSA PRIVATE KEY-----"
_PEM_END = "-----END " + "RSA PRIVATE KEY-----"
_PGP_BEGIN = "-----BEGIN " + "PGP PRIVATE KEY BLOCK-----"


_MULTILINE_CASES: tuple[tuple[str, str], ...] = (
    # Backslash line continuations.
    ("bs_password_quoted", f'password = "{_HEAD}" \\\n"{_TAIL}"'),
    ("bs_password_indented", f'password = "{_HEAD}" \\\n    "{_TAIL}"'),
    ("bs_password_bare", f"PASSWORD={_HEAD}\\\n{_TAIL}"),
    ("bs_after_equals", f'password = \\\n    "{_TAIL}"'),
    ("bs_export_env", f'export API_KEY="{_HEAD}" \\\n"{_TAIL}"'),
    ("bs_rust_const", f'const API_KEY: &str = "{_HEAD}" \\\n"{_TAIL}";'),
    ("bs_python_typed", f'password: str = "{_HEAD}" \\\n"{_TAIL}"'),
    ("bs_provider_bare", f"{_KEY}\\\n{_TAIL}"),
    ("bs_bearer_split", f"Authorization: Bearer \\\n  {_HEAD} \\\n  {_TAIL}"),
    ("bs_bearer_tail", f"Bearer {_HEAD}\\\n{_TAIL}"),
    ("bs_url_cred", f"postgres://admin:{_HEAD}\\\n{_TAIL}@db.example.com/prod"),
    # YAML / JSON / INI / HTTP-header indented & block values.
    ("yaml_pipe_block", f"password: |\n  {_HEAD}\n  {_TAIL}\nmodel: qwen-32b"),
    ("yaml_folded_block", f"api_key: >-\n  {_HEAD}\n  {_TAIL}\nmodel: qwen-32b"),
    ("yaml_next_line_value", f"password:\n  {_HEAD}\n  {_TAIL}\nmodel: qwen-32b"),
    ("ini_next_line_value", f"secret =\n  {_HEAD}\n  {_TAIL}\nmode = fast"),
    ("ini_indented_cont", f"password = {_HEAD}\n  {_TAIL}\nmode = fast"),
    ("yaml_folded_provider", f"api_key: {_KEY}\n\n\n  {_TAIL}\nmodel: qwen-32b"),
    ("yaml_token_indented", f"token: {_HEAD}\n  {_TAIL}\nmodel: qwen-32b"),
    ("http_bearer_folded", f"Authorization: Bearer {_HEAD}\n  {_TAIL}\nHost: example.com"),
    (
        "http_auth_next_line_bearer",
        f"Authorization:\n  Bearer {_HEAD}\n  {_TAIL}\nHost: example.com",
    ),
    ("http_basic_folded", f"Authorization: Basic {_HEAD}\n  {_TAIL}\nHost: example.com"),
    ("python_paren_concat", f'password = (\n    "{_HEAD}"\n    "{_TAIL}"\n)'),
    ("json_multiline_value", f'{{"password": "{_HEAD}\n{_TAIL}", "model": "qwen-32b"}}'),
    # Unclosed / multiline quotes spanning lines.
    ("multiline_double_quote", f'password = "{_HEAD}\n{_TAIL}"'),
    ("multiline_single_quote", f"secret = '{_HEAD}\n{_TAIL}'"),
    ("multiline_triple_quote", f'password = """{_HEAD}\nmiddle_secret_line\n{_TAIL}"""'),
    ("multiline_provider_open_quote", f'client = OpenAI("{_KEY}\n{_TAIL}")'),
    ("truly_unclosed_dense_tail", f'password = "{_HEAD}\n{_TAIL}'),
    # Quoted string concatenation (implicit, explicit +, comments, diff prefix).
    ("concat_implicit", f'api_key = "{_KEY}"\n"{_TAIL}"'),
    ("concat_plus", f'api_key = "{_KEY}" +\n    "{_TAIL}"'),
    ("concat_diff", f'+api_key = "{_KEY}"\n+"{_TAIL}"'),
    ("concat_comments", f'api_key = "{_KEY}"\n# comment\n// comment\n"{_TAIL}"'),
    ("concat_env_default", f'k = os.getenv("API_KEY", "{_HEAD}"\n    "{_TAIL}")'),
    ("concat_url_cred", f'"postgres://admin:{_HEAD}"\n"{_TAIL}@db.example.com/prod"'),
    ("unclosed_url_cred", f'"postgres://admin:{_HEAD}\n{_TAIL}@db.example.com/prod"'),
    ("concat_github_tok", f'tok = "{_GH}"\n"{_TAIL}"'),
    # Multiline PEM / PGP blocks (closed, truncated/unclosed, orphan END).
    ("pem_closed", f"{_PEM_BEGIN}\nMIIEfakeBase64Head012345\n{_TAIL}\n{_PEM_END}\nkeep_me = 1"),
    ("pem_unclosed", f"{_PEM_BEGIN}\nMIIEfakeBase64Head012345\n{_TAIL}\ndef keep_me(): pass"),
    ("pgp_unclosed", f"{_PGP_BEGIN}\nVersion: GnuPG\n\nMIIEfakeBase64Head012345\n{_TAIL}"),
    ("pem_orphan_end", f"keep_me = 1\nMIIEfakeBase64Head012345\n{_TAIL}\n{_PEM_END}"),
)


@pytest.mark.parametrize(
    ("name", "payload"), _MULTILINE_CASES, ids=[c[0] for c in _MULTILINE_CASES]
)
def test_scrub_text_redacts_multiline_secret_and_is_idempotent(name: str, payload: str) -> None:
    scrubbed, count = scrub_text(payload)
    assert count >= 1, name
    assert _TAIL not in scrubbed, f"{name}: tail leaked in {scrubbed!r}"
    assert _HEAD not in scrubbed, f"{name}: head leaked in {scrubbed!r}"
    assert _KEY not in scrubbed, f"{name}: key leaked in {scrubbed!r}"
    assert _GH not in scrubbed, f"{name}: github token leaked in {scrubbed!r}"
    assert scrub_text(scrubbed) == (scrubbed, 0), f"{name}: not idempotent: {scrubbed!r}"


@pytest.mark.parametrize(
    ("name", "payload"), _MULTILINE_CASES, ids=[c[0] for c in _MULTILINE_CASES]
)
def test_scrub_telemetry_text_redacts_multiline_secret_and_is_idempotent(
    name: str, payload: str
) -> None:
    scrubbed, count = scrub_telemetry_text(payload)
    assert count >= 1, name
    assert _TAIL not in scrubbed, f"{name}: tail leaked in {scrubbed!r}"
    assert _HEAD not in scrubbed, f"{name}: head leaked in {scrubbed!r}"
    assert _KEY not in scrubbed, f"{name}: key leaked in {scrubbed!r}"
    assert _GH not in scrubbed, f"{name}: github token leaked in {scrubbed!r}"
    assert find_leaks(scrubbed) == 0, f"{name}: find_leaks non-zero on {scrubbed!r}"
    assert scrub_telemetry_text(scrubbed) == (scrubbed, 0), f"{name}: not idempotent"


def test_surrounding_context_preserved_after_multiline_secrets() -> None:
    yaml_text = f"password: |\n  {_HEAD}\n  {_TAIL}\nmodel: qwen-32b\n"
    scrubbed, count = scrub_text(yaml_text)
    assert count == 1
    assert "model: qwen-32b" in scrubbed and _TAIL not in scrubbed

    json_text = f'{{"api_key": "{_KEY}",\n  "model": "qwen-32b"}}'
    scrubbed_json, count_json = scrub_text(json_text)
    assert count_json == 1
    assert json.loads(scrubbed_json) == {"api_key": "[REDACTED:api_key]", "model": "qwen-32b"}

    pem_unclosed = f"{_PEM_BEGIN}\nMIIEfakeBase64Line1\n{_TAIL}\ndef keep_me():\n    return 1\n"
    scrubbed_pem, count_pem = scrub_text(pem_unclosed)
    assert count_pem == 1
    assert _TAIL not in scrubbed_pem
    assert "def keep_me():\n    return 1" in scrubbed_pem


_ORDINARY_CODE_SAMPLES: tuple[tuple[str, str], ...] = (
    (
        "rust_lexer",
        "pub fn next_token(input: &str) -> Option<Token> {\n"
        "    let token = Token::new(Kind::Ident, 0..input.len());\n"
        "    let secret: bool = false;\n"
        "    let password: Option<String> = None;\n"
        "    Some(token)\n"
        "}\n",
    ),
    (
        "python_code",
        "def tokenize(token: str, password: str = '') -> list[str]:\n"
        "    api_key = os.environ['OPENAI_API_KEY']\n"
        "    fallback = os.getenv('API_KEY', '')\n"
        "    if secret:\n"
        "        return token.strip().split()\n"
        "    return [api_key, fallback]\n",
    ),
    (
        "git_diff",
        "diff --git a/src/lib.rs b/src/lib.rs\n"
        "--- a/src/lib.rs\n"
        "+++ b/src/lib.rs\n"
        "@@ -1,4 +1,5 @@\n"
        " fn parse(token: &str) -> usize {\n"
        "+    let token = next(it);\n"
        "+    let token_count = 4096;\n"
        "     token_count\n"
        " }\n",
    ),
    (
        "json_metrics",
        '{"prompt_tokens": 1200, "completion_tokens": 350, "secret": true, '
        '"token": "EOF", "api_key": "[REDACTED:api_key]", "model": "qwen-32b"}',
    ),
    (
        "yaml_config",
        "runtime:\n  token_limit: 8192\n  secret_enabled: false\n  password_file: /etc/cfg\n",
    ),
    (
        "python_control_flow_blocks",
        "if self.password:\n"
        "    connect(host)\n"
        "if self.password:\n"
        "    self.login(user)\n"
        "if password:\n"
        "    pass\n"
        "if password:\n"
        "    return True\n"
        "if password:\n"
        "    count = 1\n"
        "if self.password:\n"
        "    count += 1\n"
        "if self.password:\n"
        "    alpha, beta = 1, 2\n"
        "if not cfg.secret:\n"
        "    raise ValueError('missing')\n"
        "if a and b.token:\n"
        "    send_request(b.token)\n"
        "while self.token:\n"
        "    self.poll()\n"
        "+        if self.token:\n"
        "+            self.refresh()\n"
        "if a and password:\n"
        "    audit_log('ok')\n"
        "elif cfg.api_key:\n"
        "    use_key()\n"
        "if self.token: return x\n"
        "if self.password: return x\n"
        "if self.password:  # guard\n"
        "    connect(host)\n",
    ),
    (
        "logs_and_urls",
        "pytest: 12 passed in 0.42s\n"
        "Authorization:\n"
        "https://example.com:8080/v1/@scope/pkg\n"
        "$PWD=.\n"
        "PWD=/workspace/repo\n",
    ),
)


@pytest.mark.parametrize(
    ("name", "sample"), _ORDINARY_CODE_SAMPLES, ids=[c[0] for c in _ORDINARY_CODE_SAMPLES]
)
def test_ordinary_code_diffs_and_logs_untouched(name: str, sample: str) -> None:
    assert scrub_text(sample) == (sample, 0), name
    assert scrub_telemetry_text(sample) == (sample, 0), name
    assert find_leaks(sample) == 0, name


def test_indented_yaml_password_still_redacts_while_control_flow_stays_untouched() -> None:
    yaml_sample = f"password:\n  {_TAIL}\nmodel: qwen-32b\n"
    scrubbed_h, count_h = scrub_text(yaml_sample)
    assert count_h == 1 and _TAIL not in scrubbed_h and "model: qwen-32b" in scrubbed_h
    scrubbed_t, count_t = scrub_telemetry_text(yaml_sample)
    assert count_t == 1 and _TAIL not in scrubbed_t and "model: qwen-32b" in scrubbed_t
    assert find_leaks(scrubbed_t) == 0


_DOTTED_AND_CONTROL_FLOW_LEAK_CASES: tuple[tuple[str, str], ...] = (
    ("dotted_db_password_inline", f"db.password: {_FIXTURE_SECRET}"),
    ("dotted_db_password_multiline", f"db.password:\n  {_FIXTURE_SECRET}\nmodel: qwen-32b"),
    ("dotted_ab_password_multiline", f"a.b.password:\n  {_FIXTURE_SECRET}\nmodel: qwen-32b"),
    ("spring_password_unquoted", f"spring.datasource.password: {_FIXTURE_SECRET}"),
    ("spring_password_quoted", f'spring.datasource.password: "{_FIXTURE_SECRET}"'),
    ("return_obj_password", f'return {{ password: "{_FIXTURE_SECRET}" }};'),
    ("return_obj_apikey", f'return {{ apiKey: "{_FIXTURE_SECRET}", host }};'),
    ("if_connect_obj_password", f'if (x) connect({{ password: "{_FIXTURE_SECRET}" }});'),
    ("for_line_password", f"for user bob password: {_FIXTURE_SECRET}"),
    ("match_line_password", f"match found, password: {_FIXTURE_SECRET}"),
    ("raise_value_error_password", f'raise ValueError("password: {_FIXTURE_SECRET}")'),
    ("def_default_typed_password", f'def connect(password: str = "{_FIXTURE_SECRET}"):'),
    ("class_inline_typed_password", f'class C: password: str = "{_FIXTURE_SECRET}"'),
    ("login_with_password", f"Login with password: {_FIXTURE_SECRET}"),
    ("login_with_password_next_line", f"Login with password:\n{_FIXTURE_SECRET}"),
    (
        "login_with_password_next_line_indented",
        f"  Login with password:\n  {_FIXTURE_SECRET}",
    ),
    ("password_blank_line_next", f"password:\n\n{_FIXTURE_SECRET}"),
    ("password_two_blank_lines_next", f"password:\n\n\n{_FIXTURE_SECRET}"),
    ("password_crlf_blank_line_next", f"password:\r\n\r\n{_FIXTURE_SECRET}"),
    ("login_with_password_blank_line", f"Login with password:\n\n{_FIXTURE_SECRET}"),
    ("login_with_password_two_blank_lines", f"Login with password:\n\n\n{_FIXTURE_SECRET}"),
    ("login_with_password_crlf_blank_line", f"Login with password:\r\n\r\n{_FIXTURE_SECRET}"),
    (
        "login_with_password_crlf_two_blank_lines",
        f"Login with password:\r\n\r\n\r\n{_FIXTURE_SECRET}",
    ),
    ("login_with_password_dedented_next_line", f"  Login with password:\n{_FIXTURE_SECRET}"),
    (
        "login_with_password_dedented_blank_line",
        f"  Login with password:\n\n{_FIXTURE_SECRET}",
    ),
    (
        "login_with_password_trailing_words",
        f"Login with password:\n{_FIXTURE_SECRET} trailing words",
    ),
    (
        "login_with_password_quoted_trailing_words",
        f'Login with password:\n"{_FIXTURE_SECRET}" trailing words',
    ),
    ("with_password", f"with password: {_FIXTURE_SECRET}"),
    ("with_password_next_line", f"with password:\n  {_FIXTURE_SECRET}"),
    ("with_password_trailing_comment", f"with password:\n  {_FIXTURE_SECRET} # note"),
    ("with_password_blank_line_comment", f"with password:\n\n  {_FIXTURE_SECRET} # note"),
    ("with_password_quoted_trailing_comment", f'with password:\n  "{_FIXTURE_SECRET}" # note'),
    ("with_password_trailing_slash_comment", f"with password:\n  {_FIXTURE_SECRET} // note"),
    ("for_line_password_next_line", f"for user bob password:\n  {_FIXTURE_SECRET}"),
    ("return_obj_password_next_line", f'return {{ password:\n  "{_FIXTURE_SECRET}" }}'),
)


@pytest.mark.parametrize(
    ("name", "payload"),
    _DOTTED_AND_CONTROL_FLOW_LEAK_CASES,
    ids=[c[0] for c in _DOTTED_AND_CONTROL_FLOW_LEAK_CASES],
)
def test_dotted_keys_and_control_flow_lines_with_values_redact(name: str, payload: str) -> None:
    assert len(_FIXTURE_SECRET) == 16
    assert find_leaks(payload) >= 1, name
    scrubbed_t, count_t = scrub_telemetry_text(payload)
    assert count_t >= 1, name
    assert _FIXTURE_SECRET not in scrubbed_t, f"{name}: leaked in telemetry {scrubbed_t!r}"
    assert find_leaks(scrubbed_t) == 0, f"{name}: residual leak in {scrubbed_t!r}"
    assert scrub_telemetry_text(scrubbed_t) == (scrubbed_t, 0), f"{name}: telemetry not idempotent"

    scrubbed_h, count_h = scrub_text(payload)
    assert count_h >= 1, name
    assert _FIXTURE_SECRET not in scrubbed_h, f"{name}: leaked in harness {scrubbed_h!r}"
    assert scrub_text(scrubbed_h) == (scrubbed_h, 0), f"{name}: harness not idempotent"


def test_trailing_prose_preserved_after_next_line_secret() -> None:
    prose = f"Login with password:\n{_FIXTURE_SECRET} trailing words"
    scrubbed_h, count_h = scrub_text(prose)
    assert count_h == 1 and _FIXTURE_SECRET not in scrubbed_h and "trailing words" in scrubbed_h
    assert scrub_text(scrubbed_h) == (scrubbed_h, 0)

    scrubbed_t, count_t = scrub_telemetry_text(prose)
    assert count_t == 1 and _FIXTURE_SECRET not in scrubbed_t and "trailing words" in scrubbed_t
    assert find_leaks(scrubbed_t) == 0 and scrub_telemetry_text(scrubbed_t) == (scrubbed_t, 0)


_PWD_SECRET_CASES: tuple[tuple[str, str], ...] = (
    ("pwd_eq", f"pwd={_TAIL}"),
    ("pwd_colon", f"pwd: {_TAIL}"),
    ("pwd_json_text", f'{{"pwd": "{_TAIL}"}}'),
    ("pwd_query_param", f"https://example.com/login?user=alice&pwd={_TAIL}&next=home"),
    ("pwd_conn_string", f"Server=db;Uid=a;Pwd={_TAIL};"),
)


@pytest.mark.parametrize(
    ("name", "payload"), _PWD_SECRET_CASES, ids=[c[0] for c in _PWD_SECRET_CASES]
)
def test_pwd_secrets_redacted_and_detected_as_leaks(name: str, payload: str) -> None:
    assert find_leaks(payload) >= 1, name
    scrubbed_t, count_t = scrub_telemetry_text(payload)
    assert count_t >= 1, name
    assert _TAIL not in scrubbed_t, f"{name}: leaked in telemetry {scrubbed_t!r}"
    assert find_leaks(scrubbed_t) == 0, f"{name}: residual leak in {scrubbed_t!r}"
    assert scrub_telemetry_text(scrubbed_t) == (scrubbed_t, 0), f"{name}: not idempotent"

    scrubbed_h, count_h = scrub_text(payload)
    assert count_h >= 1, name
    assert _TAIL not in scrubbed_h, f"{name}: leaked in harness {scrubbed_h!r}"
    assert scrub_text(scrubbed_h) == (scrubbed_h, 0), f"{name}: harness not idempotent"


def test_pwd_shell_paths_and_dollar_pwd_untouched() -> None:
    assert scrub_text("$PWD=.") == ("$PWD=.", 0)
    assert scrub_telemetry_text("$PWD=.") == ("$PWD=.", 0)
    assert find_leaks("$PWD=.") == 0

    non_home = "PWD=/workspace/repo"
    assert scrub_text(non_home) == (non_home, 0)
    assert scrub_telemetry_text(non_home) == (non_home, 0)
    assert find_leaks(non_home) == 0

    home_pwd = "PWD=" + "/" + "home" + "/user/repo"
    assert scrub_credential_assignments(home_pwd) == (home_pwd, 0)
    expected_home = "PWD=[REDACTED:home_path]/repo"
    assert scrub_text(home_pwd) == (expected_home, 1)
    assert scrub_telemetry_text(home_pwd) == (expected_home, 1)
    assert scrub_telemetry_text(expected_home) == (expected_home, 0)
    assert find_leaks(expected_home) == 0


def test_git_ssh_remote_untouched_by_scrub_text() -> None:
    sample = "git clone git@github.com:org/repo.git\n"
    assert scrub_text(sample) == (sample, 0)


def test_prompt_and_attempt_trajectory_scrubs_multiline_secrets() -> None:
    attempt = _attempt(
        "alice",
        "multiline-patch",
        patch=f'+password = "{_HEAD}" \\\n+"{_TAIL}"\n+model = "qwen-32b"\n',
    )
    receipt = _receipt(attempt, Verdict.PASS, 1.0, 1)
    steps = (
        ToolStep(
            step_index=0,
            tool_name="bash",
            input_summary=f"export API_KEY={_KEY}\\\n{_TAIL}",
            output_summary=f"password: |\n  {_HEAD}\n  {_TAIL}\nok\n",
            exit_code=0,
            duration_ms=10,
        ),
    )
    prompt_a = f"System prompt\nAuthorization: Bearer {_HEAD}\n  {_TAIL}\nTask: optimize"
    prompt_b = (
        f"System prompt\nAuthorization: Bearer {_HEAD}\n  OTHER_TAIL_VALUE_888\nTask: optimize"
    )
    assert prompt_sha256(prompt_a) == prompt_sha256(prompt_b)
    record = build_trajectory(
        attempt=attempt,
        receipt=receipt,
        steps=steps,
        prompt_text=prompt_a,
        marginal_delta=0.1,
        reference_best=1.0,
    )
    dumped = record.model_dump_json()
    assert _TAIL not in dumped and _HEAD not in dumped and _KEY not in dumped
    assert 'model = "qwen-32b"' in record.patch_diff
    # Re-scrubbing trajectory is idempotent.
    assert scrub_trajectory(record).model_dump_json() == dumped


def test_trace_publish_scrubs_multiline_secrets_and_rejects_unscrubbed_bundle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    ledger = LedgerStore(tmp_path / "ledger")
    ledger.save_problem(_problem())
    dirty_patch = f'+api_key = "{_KEY}"\n+"{_TAIL}"\n+mode = "fast"\n'
    dirty_reason = f'password = "{_HEAD}" \\\n"{_TAIL}"'
    dirty_note = f"password: |\n  {_HEAD}\n  {_TAIL}\nstatus: ok"
    for verdict in (Verdict.PASS, Verdict.FAIL):
        a = _attempt("alice", verdict.value, patch=dirty_patch)
        ledger.save_attempt(a)
        r = _receipt(a, verdict, 1.0, 1).model_copy(
            update={"allow_unsandboxed_reason": dirty_reason}
        )
        r = r.model_copy(update={"receipt_id": compute_receipt_id(r)})
        ledger.save_receipt(r)
        step = ToolStep(
            step_index=0,
            tool_name="bash",
            input_summary=f"postgres://admin:{_HEAD}\\\n{_TAIL}@db.example.com/prod",
            output_summary=f"{_PEM_BEGIN}\nMIIEfakeBase64Head012345\n{_TAIL}",
            exit_code=0,
            duration_ms=5,
        )
        t = _trajectory(a, verdict).model_copy(
            update={"receipt_id": r.receipt_id, "reward_scalar": 1.2, "steps": (step,)}
        )
        ledger.save_trajectory(t.model_copy(update={"trajectory_id": compute_trajectory_id(t)}))
    with TelemetryStore(tmp_path / "db") as store:
        for kind in (EventKind.BOARD_POST, EventKind.FRONTIER_UPDATE):
            store.append("run-1", kind=kind, tick=1, ts_ms=1, payload={"note": dirty_note})

    bundle_dir = tmp_path / "bundle"
    build_trace(
        tmp_path / "ledger",
        bundle_dir,
        "run-1",
        DetailLevel.FULL,
        tmp_path / "db",
        None,
        (),
        scrub_text,
        _datasets,
        all_problems=True,
    )
    verify_trace(bundle_dir, scrub_text)

    # Publish without --dry-run via recording transport and inspect every uploaded byte.
    transport = _RecordingTransport()
    monkeypatch.setattr("swarmlab.telemetry.r2_publisher.UrllibTransport", lambda: transport)
    config = _config()
    monkeypatch.setenv("SWARMLAB_R2_ACCESS_KEY_ID", config.access_key_id)
    monkeypatch.setenv("SWARMLAB_R2_SECRET_ACCESS_KEY", config.secret_access_key)
    rc = main(
        [
            "traces",
            "publish",
            "--bundle",
            str(bundle_dir),
            "--endpoint",
            config.endpoint,
            "--bucket",
            config.bucket,
            "--prefix",
            "demo",
        ]
    )
    assert rc == 0
    _ = capsys.readouterr()
    assert len(transport.calls) >= 5
    for _, url, _, body in transport.calls:
        text = gzip.decompress(body).decode() if url.endswith(".gz") else body.decode()
        assert _TAIL not in text and _HEAD not in text and _KEY not in text, url

    # Telemetry event projection also strips multiline secrets with 0 remaining leaks.
    ev = build_event(
        run_id="run-1",
        seq=1,
        tick=1,
        ts_ms=1,
        kind=EventKind.BOARD_POST,
        payload={"body": dirty_note},
    )
    projected = project_event_for_export(ev, DetailLevel.FULL)
    assert event_leak_count(projected) == 0
    assert _TAIL not in json.dumps(projected.model_dump(mode="json"))

    # Tampering a bundle with an unredacted multiline secret fails verify and blocks publish.
    transport.calls.clear()
    readme = bundle_dir / "README.md"
    leaked_readme = f'password = "{_HEAD}" \\\n"{_TAIL}"\n'.encode()
    readme.write_bytes(leaked_readme)
    index = bundle_dir / INDEX
    manifest = json.loads(index.read_bytes())
    manifest["files"]["README.md"] = {
        "bytes": len(leaked_readme),
        "sha256": hashlib.sha256(leaked_readme).hexdigest(),
    }
    manifest.pop("manifest_sha256")
    manifest["manifest_sha256"] = canonical_sha256(manifest)
    index.write_bytes(canonical_json_bytes(manifest))
    assert (
        main(
            [
                "traces",
                "publish",
                "--bundle",
                str(bundle_dir),
                "--endpoint",
                config.endpoint,
                "--bucket",
                config.bucket,
                "--prefix",
                "demo",
            ]
        )
        != 0
    )
    assert not transport.calls


def _cpu(fn: Callable[[str], object], text: str) -> float:
    best = float("inf")
    for _ in range(2):
        t0 = time.process_time()
        fn(text)
        best = min(best, time.process_time() - t0)
    return max(best, 0.002)


_SCALING_SHAPES: dict[str, tuple[str, str, str]] = {
    "comment_assigns": ("", '# api_key = "x"\n', ""),
    "unclosed_quotes": ("", 'password = "x\n', ""),
    "unclosed_pems": ("", f"{_PEM_BEGIN} ", ""),
    "bearer_spaces": ("", "Bearer" + " " * 64 + "x\n", ""),
    "backslash_urls": ("", "postgres://user:pass\\\n", ""),
    "clean_code": ("", "let token = Token::new(kind, span);\n", ""),
    "single_line_compact_json_password": (
        "[",
        '{"password":"fixture-value"},',
        '{"password":"fixture-value"}]',
    ),
    "single_line_minified_logprob_json": (
        "[",
        '{"token":"normalize","logprob":-0.123},',
        '{"token":"end","logprob":-0.01}]',
    ),
    "single_line_query_string_token": (
        "https://example.com/api?a=1",
        "&token=abcdef123456",
        "",
    ),
    "single_line_repeated_password_eq": ("", "password=abcdef ", ""),
    "single_line_repeated_sk_keys": ("", f"{_KEY} ", ""),
    "repeated_empty_password_headers": ("", "Login with password:\n\n", ""),
    "repeated_control_flow_blocks": ("", "if self.password:\n    connect(host)\n", ""),
    "repeated_typed_assign_commas": ("", f"password: {_FIXTURE_SECRET}, user=bob\n", ""),
    "repeated_unmatched_closers": ("", "password=" + ")" * 32 + " ", ""),
    "single_line_many_parens": ("", "password=Zq7(vXk29LmPw4Rt ", ""),
}


@pytest.mark.parametrize("shape", _SCALING_SHAPES)
def test_multiline_scrubbers_scale_linearly_to_one_mebibyte(shape: str) -> None:
    prefix, unit, suffix = _SCALING_SHAPES[shape]
    for fn in (scrub_text, scrub_telemetry_text):
        small = prefix + unit * (32_768 // len(unit)) + suffix
        large = prefix + unit * (1_048_576 // len(unit)) + suffix
        # 32x input: linear is ~32x, quadratic is ~1024x.
        t_small = _cpu(fn, small)
        t_large = _cpu(fn, large)
        assert t_large < 2.5, f"{shape} {fn.__name__}: 1 MiB took {t_large:.2f}s"
        assert t_large / t_small < 96, f"{shape} {fn.__name__}: {t_small:.4f}s -> {t_large:.4f}s"


def test_p0_1_typed_assign_does_not_eat_trailing_kv_pairs() -> None:
    secret = _FIXTURE_SECRET
    cases = (
        (f"password: {secret}, user=bob", ", user=bob"),
        (f"password: {secret} user=bob", " user=bob"),
        (f"password: {secret}, host=db1, port=5432", ", host=db1, port=5432"),
        (f"api_key: {secret}, region=us", ", region=us"),
        (f"token: {secret}, user=bob", ", user=bob"),
    )
    for payload, keep_tail in cases:
        scrubbed_t, count_t = scrub_telemetry_text(payload)
        assert count_t == 1, payload
        assert secret not in scrubbed_t, f"leaked in telemetry: {scrubbed_t!r}"
        assert keep_tail in scrubbed_t, f"corrupted tail in telemetry: {scrubbed_t!r}"
        assert find_leaks(scrubbed_t) == 0
        assert scrub_telemetry_text(scrubbed_t) == (scrubbed_t, 0)

        scrubbed_h, count_h = scrub_text(payload)
        assert count_h == 1, payload
        assert secret not in scrubbed_h, f"leaked in harness: {scrubbed_h!r}"
        assert keep_tail in scrubbed_h, f"corrupted tail in harness: {scrubbed_h!r}"
        assert scrub_text(scrubbed_h) == (scrubbed_h, 0)

    # Genuine typed assignments still preserve the type annotation and redact the value.
    typed_with_secret = (
        f'password: str = "{secret}"',
        f'password: Optional[str] = "{secret}"',
        f'password: str | None = "{secret}"',
        f'let password: Option<String> = "{secret}";',
        f'const token: string | undefined = "{secret}";',
        f'password: dict[str, str] = "{secret}"',
    )
    for payload in typed_with_secret:
        scrubbed_t, count_t = scrub_telemetry_text(payload)
        assert count_t == 1 and secret not in scrubbed_t and find_leaks(scrubbed_t) == 0
        assert scrub_telemetry_text(scrubbed_t) == (scrubbed_t, 0)
        scrubbed_h, count_h = scrub_text(payload)
        assert count_h == 1 and secret not in scrubbed_h
        assert scrub_text(scrubbed_h) == (scrubbed_h, 0)

    # Genuine typed assignments with non-secret defaults stay untouched.
    typed_clean = (
        "password: str | None = None",
        "let password: Option<String> = None;",
        "const token: string | undefined = undefined;",
        "password: dict[str, str] = {}",
    )
    for sample in typed_clean:
        assert scrub_text(sample) == (sample, 0), sample
        assert scrub_telemetry_text(sample) == (sample, 0), sample
        assert find_leaks(sample) == 0, sample


def test_p0_2_numeric_and_bracket_secrets_redact_while_code_constructs_stay_clean() -> None:
    bracket_pw = "Zq7" + "(vXk29LmPw4Rt"
    secret_cases = (
        ("digits_eq", "password=84629175", "84629175"),
        ("digits_colon", "password: 84629175", "84629175"),
        ("digits_pin4", "password=8462", "8462"),
        ("digits_token", "token=84629175", "84629175"),
        ("digits_apikey", "api_key: 84629175", "84629175"),
        ("paren_open_colon", f"password: {bracket_pw}", "vXk29LmPw4Rt"),
        ("paren_open_eq", f"password={bracket_pw}", "vXk29LmPw4Rt"),
        ("paren_close", "password: Zq7" + ")vXk29LmPw4Rt", "vXk29LmPw4Rt"),
        ("paren_both", "password: Zq7" + "(vXk)29LmPw4Rt", "29LmPw4Rt"),
        ("paren_lead", "password=(" + "Zq7vXk29LmPw4Rt", "Zq7vXk29LmPw4Rt"),
        ("bracket_open", "password: Zq7" + "[vXk29LmPw4Rt", "vXk29LmPw4Rt"),
        ("bracket_close", "password: Zq7" + "]vXk29LmPw4Rt", "vXk29LmPw4Rt"),
        ("brace_open", "password: Zq7" + "{vXk29LmPw4Rt", "vXk29LmPw4Rt"),
        ("brace_close", "password: Zq7" + "}vXk29LmPw4Rt", "vXk29LmPw4Rt"),
    )
    for name, payload, probe in secret_cases:
        scrubbed_t, count_t = scrub_telemetry_text(payload)
        assert count_t >= 1 and probe not in scrubbed_t, f"{name} tel: {scrubbed_t!r}"
        assert find_leaks(scrubbed_t) == 0, f"{name} tel find_leaks: {scrubbed_t!r}"
        assert scrub_telemetry_text(scrubbed_t) == (scrubbed_t, 0)

        scrubbed_h, count_h = scrub_text(payload)
        assert count_h >= 1 and probe not in scrubbed_h, f"{name} harness: {scrubbed_h!r}"
        assert scrub_text(scrubbed_h) == (scrubbed_h, 0)

    clean_code = (
        'password = os.environ.get("FOO")',
        "password = read_secret()",
        'password = cfg["password"]',
        "password = env[0]",
        "password: {}",
        "password: []",
        "password: ()",
        "let token = 0;",
        "password: Optional[str]",
        "password: Option<String>",
    )
    for sample in clean_code:
        assert scrub_text(sample) == (sample, 0), sample
        assert scrub_telemetry_text(sample) == (sample, 0), sample
        assert find_leaks(sample) == 0, sample


def test_p0_3_next_line_secrets_and_code_distinctions() -> None:
    s = _FIXTURE_SECRET
    b64_1 = "dGVzdD" + "EyMzQ="
    b64_2 = "dGVzdD" + "EyMzQ=="
    mid_eq = "s9Km2Pq7" + "=ab12"
    next_line_cases = (
        (f'Login with password:\n"{s}".', s, "."),
        (f"Login with password:\n'{s}'.", s, "."),
        (f"Login with password:\n`{s}`.", s, "."),
        (f'Login with password:\n"{s}". Next sentence.', s, ". Next sentence."),
        (f"Login with password:\n{s}, user=bob", s, ", user=bob"),
        (f"Login with password:\n{s}, host=db1, port=5432", s, ", host=db1, port=5432"),
        (f"Login with password:\n{s}: use it", s, ": use it"),
        (f"Login with password:\n{mid_eq}", "s9Km2Pq7", ""),
        (f"Login with password:\n{b64_1}", "dGVzdD", ""),
        (f"Login with password:\n{b64_2}", "dGVzdD", ""),
        (f'Login with password:\n"{b64_1}"', "dGVzdD", ""),
        (f"Login with password:\n{b64_2}.", "dGVzdD", ""),
    )
    for payload, probe, keep_tail in next_line_cases:
        scrubbed_t, count_t = scrub_telemetry_text(payload)
        assert count_t >= 1 and probe not in scrubbed_t, f"tel: {payload!r} -> {scrubbed_t!r}"
        if keep_tail:
            assert keep_tail in scrubbed_t, f"tel tail lost: {scrubbed_t!r}"
        assert find_leaks(scrubbed_t) == 0
        assert scrub_telemetry_text(scrubbed_t) == (scrubbed_t, 0)

        scrubbed_h, count_h = scrub_text(payload)
        assert count_h >= 1 and probe not in scrubbed_h, f"harness: {payload!r} -> {scrubbed_h!r}"
        if keep_tail:
            assert keep_tail in scrubbed_h, f"harness tail lost: {scrubbed_h!r}"
        assert scrub_text(scrubbed_h) == (scrubbed_h, 0)

    # Attribute access after quoted literal and genuine Python tuple unpacking stay untouched.
    clean_next_line = (
        'if self.password:\n    "hello".format(x)\n',
        'if self.password:\n    "hello".strip()\n',
        'if self.password:\n    "hello".env\n',
        "if self.password:\n    alpha, beta = 1, 2\n",
    )
    for sample in clean_next_line:
        assert scrub_text(sample) == (sample, 0), sample
        assert scrub_telemetry_text(sample) == (sample, 0), sample
        assert find_leaks(sample) == 0, sample


def test_differential_matrix_against_legacy_f49de46_telemetry_and_harness_regexes() -> None:
    """Zero regressions against f49de46 telemetry & harness regexes across header x shape matrix."""
    legacy_cred_name = (
        r"(?:api[_-]?key|access[_-]?key|secret(?:[_-]?key)?|client[_-]?secret|auth[_-]?token|"
        r"access[_-]?token|refresh[_-]?token|token|passwd|password|pwd)"
    )
    legacy_telemetry_re = re.compile(
        r"(?i)\b(" + legacy_cred_name + r"""["']?\s*[:=]\s*)["']?(?!\[REDACTED)[^\s"',;&]{4,}"""
    )
    legacy_harness_re = re.compile(
        r"""(?i)\b(?:password|secret)[ \t]*=[ \t]*"""
        r"""(?:"[^"\r\n]*"(?!")|'[^'\r\n]*'(?!')|["'][^\r\n]*|[^\s;&,]+)"""
    )

    headers = (
        "password=",
        "password: ",
        "password:\n",
        "password:\n  ",
        "password:\n\n",
        "password:\r\n\r\n",
        "secret=",
        "secret: ",
        "api_key=",
        "api_key: ",
        "api_key:\n  ",
        "token=",
        "token: ",
        "token:\n  ",
        "pwd=",
        "pwd: ",
        '"password": ',
        '"api_key": ',
        "Login with password: ",
        "Login with password:\n",
        "Login with password:\n  ",
        "Login with password:\n\n",
        "Login with password:\r\n\r\n",
        "with password:\n  ",
        "db.password: ",
    )
    secret_specs = (
        ("alnum16", _FIXTURE_SECRET, "Vx4Ln8Rz"),
        ("digits8", "8462" + "9175", "84629175"),
        ("digits4", "84" + "62", "8462"),
        ("paren_open", "Zq7" + "(vXk29LmPw4Rt", "vXk29LmPw4Rt"),
        ("paren_close", "Zq7" + ")vXk29LmPw4Rt", "vXk29LmPw4Rt"),
        ("paren_both", "Zq7" + "(vXk)29LmPw4Rt", "29LmPw4Rt"),
        ("paren_lead", "(" + "Zq7vXk29LmPw4Rt", "Zq7vXk29LmPw4Rt"),
        ("paren_lead_close", ")" + "Zq7vXk29LmPw4Rt", "Zq7vXk29LmPw4Rt"),
        ("bracket_open", "Zq7" + "[vXk29LmPw4Rt", "vXk29LmPw4Rt"),
        ("bracket_close", "Zq7" + "]vXk29LmPw4Rt", "vXk29LmPw4Rt"),
        ("brace_open", "Zq7" + "{vXk29LmPw4Rt", "vXk29LmPw4Rt"),
        ("brace_close", "Zq7" + "}vXk29LmPw4Rt", "vXk29LmPw4Rt"),
        ("b64_eq1", "dGVzdD" + "EyMzQ=", "dGVzdD"),
        ("b64_eq2", "dGVzdD" + "EyMzQ==", "dGVzdD"),
        ("mid_eq", "s9Km2Pq7" + "=ab12", "s9Km2Pq7"),
        ("mid_colon", "s9Km2Pq7" + ":ab12", "s9Km2Pq7"),
    )
    wrappers = (
        ("bare", "{s}"),
        ("dquote", '"{s}"'),
        ("squote", "'{s}'"),
        ("bquote", "`{s}`"),
        ("dquote_dot", '"{s}".'),
        ("squote_dot", "'{s}'."),
        ("bquote_dot", "`{s}`."),
        ("comma_user", "{s}, user=bob"),
        ("space_user", "{s} user=bob"),
        ("comma_host_port", "{s}, host=db1, port=5432"),
        ("colon_use_it", "{s}: use it"),
        ("comment_hash", "{s} # note"),
        ("comment_slash", "{s} // note"),
    )

    telemetry_checked = 0
    harness_checked = 0
    for header in headers:
        for sname, secret, probe in secret_specs:
            for wname, template in wrappers:
                payload = header + template.format(s=secret)
                old_tel = legacy_telemetry_re.sub(r"\1[REDACTED:password]", payload)
                if probe not in old_tel:
                    telemetry_checked += 1
                    new_tel, count_tel = scrub_telemetry_text(payload)
                    assert count_tel >= 1 and probe not in new_tel, (
                        f"telemetry regression ({sname}/{wname}): {payload!r} -> {new_tel!r}"
                    )
                    assert find_leaks(new_tel) == 0, f"residual leak ({sname}/{wname}): {new_tel!r}"
                    assert scrub_telemetry_text(new_tel) == (new_tel, 0), (
                        f"not idempotent ({sname}/{wname}): {new_tel!r}"
                    )

                old_har = legacy_harness_re.sub("[REDACTED:credential]", payload)
                if probe not in old_har:
                    harness_checked += 1
                    new_har, count_har = scrub_text(payload)
                    assert count_har >= 1 and probe not in new_har, (
                        f"harness regression ({sname}/{wname}): {payload!r} -> {new_har!r}"
                    )
                    assert scrub_text(new_har) == (new_har, 0), (
                        f"harness not idempotent ({sname}/{wname}): {new_har!r}"
                    )

    assert telemetry_checked >= 3_500
    assert harness_checked >= 200

    # Explicit allowlist: intentional code shapes that legacy f49de46 over-redacted stay clean.
    intentional_code_allowlist = (
        "if password:\n    pass\n",
        "if self.password:\n    alpha, beta = 1, 2\n",
        'password = os.environ.get("FOO")',
        'password = cfg["password"]',
        "password = env[0]",
        "PWD=/workspace/repo",
        "password: str | None = None",
        "let password: Option<String> = None;",
        "let token = 0;",
    )
    for sample in intentional_code_allowlist:
        assert scrub_telemetry_text(sample) == (sample, 0), sample
        assert scrub_text(sample) == (sample, 0), sample
        assert find_leaks(sample) == 0, sample


def test_r7_p0_1_mid_token_quotes_in_unquoted_secrets_and_outer_wrappers() -> None:
    """Mid-token quotes never split unquoted secrets while outer quoted wrappers stay intact."""
    s_squote = "Zq7" + "'vXk29LmPw4Rt"
    s_dquote = "Zq7" + '"vXk29LmPw4Rt'
    s_dquote2 = "Ab3" + '"cDe45FgHi6Jk'
    cases = (
        (f"password={s_squote}", "vXk29LmPw4Rt"),
        (f"password={s_dquote}", "vXk29LmPw4Rt"),
        (f"token={s_squote}", "vXk29LmPw4Rt"),
        (f"secret = {s_dquote}", "vXk29LmPw4Rt"),
        (f"don't leak password={s_squote}", "vXk29LmPw4Rt"),
        (f"users' password={s_squote}", "vXk29LmPw4Rt"),
        (f"password={s_dquote} secret={s_dquote2}", "cDe45FgHi6Jk"),
    )
    for payload, probe in cases:
        har, hcount = scrub_text(payload)
        tel, tcount = scrub_telemetry_text(payload)
        assert hcount >= 1 and probe not in har and "Zq7" not in har, (payload, har)
        assert tcount >= 1 and probe not in tel and "Zq7" not in tel, (payload, tel)
        assert find_leaks(tel) == 0, (payload, tel)
        assert scrub_text(har) == (har, 0)
        assert scrub_telemetry_text(tel) == (tel, 0)

    # Outer JSON / string wrappers keep their closing delimiters intact.
    json_payload = '{"password": "' + "abc" + '"}'
    assert scrub_telemetry_text(json_payload) == ('{"password": "[REDACTED:password]"}', 1)
    assert scrub_text(json_payload) == ('{"password": "[REDACTED:credential]"}', 1)

    dq_wrapped = '"password=' + "abc" + '"'
    assert scrub_telemetry_text(dq_wrapped) == ('"password=[REDACTED:password]"', 1)
    assert scrub_text(dq_wrapped) == ('"[REDACTED:credential]"', 1)

    sq_wrapped = "'password=" + "abc" + "'"
    assert scrub_telemetry_text(sq_wrapped) == ("'password=[REDACTED:password]'", 1)
    assert scrub_text(sq_wrapped) == ("'[REDACTED:credential]'", 1)

    dq_inner_sq = f'print("password={s_squote}")'
    assert scrub_telemetry_text(dq_inner_sq) == ('print("password=[REDACTED:password]")', 1)
    assert scrub_text(dq_inner_sq) == ('print("[REDACTED:credential]")', 1)

    json_msg = '{"msg": "password=' + "abc" + '"}'
    assert scrub_telemetry_text(json_msg) == ('{"msg": "password=[REDACTED:password]"}', 1)
    assert scrub_text(json_msg) == ('{"msg": "[REDACTED:credential]"}', 1)


def test_r7_p0_2_typed_assign_rejects_secret_atoms_with_type_operators() -> None:
    """Secrets with ?/&/|/<> before = are never misparsed as type annotations."""
    secret_cases = (
        ("password: " + "s9Km2Pq7" + "?=ab12", ("s9Km2Pq7", "ab12")),
        ("password: " + "s9Km2Pq7" + "&xK8wd=ab12", ("s9Km2Pq7", "xK8wd", "ab12")),
        ("password: " + "s9Km2Pq7" + "|xK8wd=ab12", ("s9Km2Pq7", "xK8wd", "ab12")),
        ("password: " + "s9Km2Pq7" + "<xK>=ab12", ("s9Km2Pq7", "xK", "ab12")),
        ("password: str|" + "xK8wd" + "=ab12", ("xK8wd", "ab12")),
        ("password: Optional[" + "s9Km2Pq7" + "] = ab12", ("s9Km2Pq7",)),
    )
    for payload, probes in secret_cases:
        har, hcount = scrub_text(payload)
        tel, tcount = scrub_telemetry_text(payload)
        assert hcount >= 1, (payload, har)
        assert tcount >= 1, (payload, tel)
        for probe in probes:
            assert probe not in har, (payload, har)
            assert probe not in tel, (payload, tel)
        assert find_leaks(tel) == 0, (payload, tel)
        assert scrub_text(har) == (har, 0)
        assert scrub_telemetry_text(tel) == (tel, 0)

    real_typed = (
        "password: str = None",
        "password: Optional[str] = None",
        "password: str | None = None",
        "password: Option<String> = None",
        "password: string | undefined = undefined",
        'password: &\'static str = ""',
        "password: dict[str, str] = {}",
    )
    for sample in real_typed:
        assert scrub_text(sample) == (sample, 0), sample
        assert scrub_telemetry_text(sample) == (sample, 0), sample
        assert find_leaks(sample) == 0, sample


def test_r7_p0_3_python_function_signatures_preserved_and_secrets_preserve_closers() -> None:
    """Common Python signatures stay untouched; secrets inside signatures keep trailing `):`."""
    clean_sigs = (
        "def f(password: str = None):",
        "def f(password: str | None = None):",
        "def f(token=None):",
        "def __init__(self, passwd=None):",
        "def f(password: str):",
        "def f(password: Optional[str] = None):",
    )
    for sig in clean_sigs:
        assert scrub_text(sig) == (sig, 0), sig
        assert scrub_telemetry_text(sig) == (sig, 0), sig
        assert find_leaks(sig) == 0, sig

    secret_val = "real" + "Secret123"
    quoted_sig = f'def f(password="{secret_val}"):'
    har_q, hq_count = scrub_text(quoted_sig)
    tel_q, tq_count = scrub_telemetry_text(quoted_sig)
    assert hq_count == 1 and secret_val not in har_q and har_q.endswith("):"), har_q
    assert tq_count == 1 and secret_val not in tel_q and tel_q.endswith("):"), tel_q
    assert find_leaks(tel_q) == 0

    bare_closer = f"password={secret_val}):"
    har_b, hb_count = scrub_text(bare_closer)
    tel_b, tb_count = scrub_telemetry_text(bare_closer)
    assert hb_count == 1 and har_b == "[REDACTED:credential]):", har_b
    assert tb_count == 1 and tel_b == "password=[REDACTED:password]):", tel_b
    assert find_leaks(tel_b) == 0


def test_r7_p1_pct_format_parser_is_linear_without_backtracking() -> None:
    """Deterministic % format parser handles adversarial zero runs in < 10 ms."""
    evil = "password=%" + ("0" * 2000) + "!"
    t0 = time.perf_counter()
    har, hcount = scrub_text(evil)
    t1 = time.perf_counter()
    tel, tcount = scrub_telemetry_text(evil)
    t2 = time.perf_counter()

    assert (t1 - t0) < 0.01, f"scrub_text took {(t1 - t0) * 1000:.2f}ms"
    assert (t2 - t1) < 0.01, f"scrub_telemetry_text took {(t2 - t1) * 1000:.2f}ms"
    assert hcount == 1 and "0000" not in har
    assert tcount == 1 and "0000" not in tel
    assert find_leaks(tel) == 0

    for benign_fmt in (
        "password=%s",
        "password=%(pw)s",
        "password=%08x",
        "password=%-10.2Lf",
        "password=%1$s",
    ):
        assert scrub_text(benign_fmt) == (benign_fmt, 0), benign_fmt
        assert scrub_telemetry_text(benign_fmt) == (benign_fmt, 0), benign_fmt


def test_r7_p2_shell_vars_allow_mixed_case_and_redact_digit_and_entropy_tokens() -> None:
    """Mixed-case shell vars stay clean while $84629175 and high-entropy $ tokens are redacted."""
    clean_vars = (
        "password=$myPassword",
        "password=${DB_PASS}",
        "password=$db_pass",
        "password=${myPassword}",
    )
    for sample in clean_vars:
        assert scrub_text(sample) == (sample, 0), sample
        assert scrub_telemetry_text(sample) == (sample, 0), sample
        assert find_leaks(sample) == 0, sample

    secret_dollar_cases = (
        ("password=$" + "8462" + "9175", "84629175"),
        ("password=$" + "s9Km2" + "Pq7", "s9Km2Pq7"),
        ("password=${" + "8462" + "9175}", "84629175"),
    )
    for payload, probe in secret_dollar_cases:
        har, hcount = scrub_text(payload)
        tel, tcount = scrub_telemetry_text(payload)
        assert hcount == 1 and probe not in har, (payload, har)
        assert tcount == 1 and probe not in tel, (payload, tel)
        assert find_leaks(tel) == 0, (payload, tel)


def test_r8_p0_shell_param_expansion_defaults_and_quoted_call_args_redacted() -> None:
    """Literal defaults in ${VAR:-secret} and secret/fallback quoted call args are redacted."""
    sec = "s9Km2Pq7" + "xK8wd"
    shell_secret_cases = (
        f"password=${{DB_PASS:-{sec}}}",
        f"docker run -e password=${{DB_PASS:={sec}}} img",
        f"password=${{DB_PASS-{sec}}}",
        f"password=${{DB_PASS+{sec}}}",
        f"password=${{DB_PASS:+{sec}}}",
        f"password=${{DB_PASS?{sec}}}",
        f"password=${{DB_PASS:?{sec}}}",
        f"password=${{DB_PASS={sec}}}",
        f"token=${{API_TOKEN:-{sec}}}",
        f"password: ${{DB_PASS:-{sec}}}",
        f"password=${{DB_PASS:-${{OTHER:-{sec}}}}}",
        f"password=${{DB_PASS:-a::{sec}}}",
    )
    for payload in shell_secret_cases:
        har, hcount = scrub_text(payload)
        tel, tcount = scrub_telemetry_text(payload)
        assert hcount >= 1 and sec not in har, (payload, har)
        assert tcount >= 1 and sec not in tel, (payload, tel)
        assert find_leaks(tel) == 0, (payload, tel)
        assert scrub_text(har) == (har, 0)
        assert scrub_telemetry_text(tel) == (tel, 0)

    shell_clean_cases = (
        "password=${DB_PASS}",
        "password=${DB_PASS:-}",
        "password=${DB_PASS:=}",
        "password=${DB_PASS:-$OTHER_PASS}",
        "password=${DB_PASS:-${OTHER_PASS}}",
        "token=${API_TOKEN}",
        "password: ${DB_PASS}",
    )
    for sample in shell_clean_cases:
        assert scrub_text(sample) == (sample, 0), sample
        assert scrub_telemetry_text(sample) == (sample, 0), sample
        assert find_leaks(sample) == 0, sample

    call_secret_cases = (
        (f'password=get("{sec}")', sec),
        (f'password = func("{sec}")', sec),
        (f'password=os.getenv("DB_PASS", "{sec}")', sec),
        (f'password = os.getenv("DB_PASS", "{sec}")', sec),
        (f'password = os.environ.get("DB_PASS", "{sec}")', sec),
        (f'password = config.get("db_pass", "{sec}")', sec),
        (f'password = os.getenv("DB_PASS", default="{sec}")', sec),
        ('password = os.getenv("DB_PASS", "change' + 'me")', "changeme"),
        (f'password = std::env::var("{sec}")', sec),
        (f'password = ["{sec}"]', sec),
    )
    for payload, probe in call_secret_cases:
        har, hcount = scrub_text(payload)
        tel, tcount = scrub_telemetry_text(payload)
        assert hcount >= 1 and probe not in har, (payload, har)
        assert tcount >= 1 and probe not in tel, (payload, tel)
        assert find_leaks(tel) == 0, (payload, tel)
        assert scrub_text(har) == (har, 0)
        assert scrub_telemetry_text(tel) == (tel, 0)

    call_clean_cases = (
        'password = os.environ.get("DB_PASSWORD")',
        'password = getenv("API_KEY")',
        'password = os.getenv("API_KEY", "")',
        'password = os.getenv("API_KEY", None)',
        'password = os.getenv("DB_PASS", os.getenv("FALLBACK_PASS"))',
        'password = os.environ["OPENAI_API_KEY"]',
        'password = cfg["password"]',
        'password = config.get("db.password")',
        'password = std::env::var("DB_PASSWORD")',
    )
    for sample in call_clean_cases:
        assert scrub_text(sample) == (sample, 0), sample
        assert scrub_telemetry_text(sample) == (sample, 0), sample
        assert find_leaks(sample) == 0, sample


def test_r8_p1_closing_quotes_preserved_across_triple_quotes_and_operators() -> None:
    """Multiline triple-quote delimiters and single-line quotes before operators stay intact."""
    sec = "s9Km2Pq7" + "xK8wd"
    py_dq = f'x = """\npassword={sec}"""\ny = 1\n'
    har_dq, hcount_dq = scrub_text(py_dq)
    tel_dq, tcount_dq = scrub_telemetry_text(py_dq)
    assert hcount_dq == 1 and har_dq == 'x = """\n[REDACTED:credential]"""\ny = 1\n'
    assert tcount_dq == 1 and tel_dq == 'x = """\npassword=[REDACTED:password]"""\ny = 1\n'
    compile(har_dq, "<scrub_text>", "exec")
    compile(tel_dq, "<scrub_telemetry_text>", "exec")
    assert find_leaks(tel_dq) == 0

    py_sq = f"x = '''\npassword={sec}'''\ny = 1\n"
    har_sq, hcount_sq = scrub_text(py_sq)
    tel_sq, tcount_sq = scrub_telemetry_text(py_sq)
    assert hcount_sq == 1 and har_sq == "x = '''\n[REDACTED:credential]'''\ny = 1\n"
    assert tcount_sq == 1 and tel_sq == "x = '''\npassword=[REDACTED:password]'''\ny = 1\n"
    compile(har_sq, "<scrub_text>", "exec")
    compile(tel_sq, "<scrub_telemetry_text>", "exec")
    assert find_leaks(tel_sq) == 0

    # Without an active matching triple-quote opener, triple quotes in unquoted tokens are redacted.
    orphan_tq = f'password={sec}"""\ny = 1\n'
    assert scrub_text(orphan_tq) == ("[REDACTED:credential]\ny = 1\n", 1)
    assert scrub_telemetry_text(orphan_tq) == ("password=[REDACTED:password]\ny = 1\n", 1)

    # Single-line closing quotes followed by `[ % + / | > < \` preserve closing quote + suffix.
    operator_cases = (
        (
            f'"password={sec}"[1:]',
            '"[REDACTED:credential]"[1:]',
            '"password=[REDACTED:password]"[1:]',
        ),
        (
            f'"password={sec}"%y',
            '"[REDACTED:credential]"%y',
            '"password=[REDACTED:password]"%y',
        ),
        (
            f'<a href="?password={sec}">link</a>',
            '<a href="?[REDACTED:credential]">link</a>',
            '<a href="?password=[REDACTED:password]">link</a>',
        ),
        (
            f'"password={sec}"+"x"',
            '"[REDACTED:credential]"+"x"',
            '"password=[REDACTED:password]"+"x"',
        ),
        (
            f'"password={sec}"/x',
            '"[REDACTED:credential]"/x',
            '"password=[REDACTED:password]"/x',
        ),
        (
            f'"password={sec}"|cat',
            '"[REDACTED:credential]"|cat',
            '"password=[REDACTED:password]"|cat',
        ),
        (
            f'"password={sec}"<x',
            '"[REDACTED:credential]"<x',
            '"password=[REDACTED:password]"<x',
        ),
        (
            f'"password={sec}"\\',
            '"[REDACTED:credential]"\\',
            '"password=[REDACTED:password]"\\',
        ),
    )
    for payload, exp_har, exp_tel in operator_cases:
        assert scrub_text(payload) == (exp_har, 1), payload
        assert scrub_telemetry_text(payload) == (exp_tel, 1), payload
        assert find_leaks(exp_tel) == 0, payload

    # Mid-token quotes in unquoted secrets (including after a closed triple-quote) still redact fully.
    s_sq = "Zq7" + "'vXk29LmPw4Rt"
    s_dq = "Zq7" + '"vXk29LmPw4Rt'
    after_tq = f'x = """\npassword={sec}"""\npassword={s_dq}\n'
    har_a, hc_a = scrub_text(after_tq)
    tel_a, tc_a = scrub_telemetry_text(after_tq)
    assert hc_a == 2 and "vXk29LmPw4Rt" not in har_a and sec not in har_a
    assert tc_a == 2 and "vXk29LmPw4Rt" not in tel_a and sec not in tel_a
    assert find_leaks(tel_a) == 0
    for mid in (f"password={s_sq}", f"password={s_dq}"):
        h, hc = scrub_text(mid)
        t, tc = scrub_telemetry_text(mid)
        assert hc == 1 and "vXk29LmPw4Rt" not in h
        assert tc == 1 and "vXk29LmPw4Rt" not in t
        assert find_leaks(t) == 0


def test_r8_p1_repeated_non_secret_headers_in_unbroken_token_scale_linearly() -> None:
    """Repeated non-secret headers inside one unbroken token run in linear O(N) time."""
    patterns = (
        "password=a::",
        "password=None,",
        "token=foo|",
        "password=foo&",
        "password=f():",
        "password=self.x|",
        "password=${A}:",
    )
    for pat in patterns:
        payload_32k = pat * (32_768 // len(pat))
        t0 = time.perf_counter()
        scrub_text(payload_32k)
        t1 = time.perf_counter()
        scrub_telemetry_text(payload_32k)
        t2 = time.perf_counter()
        har_ms = (t1 - t0) * 1000.0
        tel_ms = (t2 - t1) * 1000.0
        assert har_ms < 200.0, f"scrub_text({pat!r} x 32KB) took {har_ms:.1f}ms"
        assert tel_ms < 200.0, f"scrub_telemetry_text({pat!r} x 32KB) took {tel_ms:.1f}ms"

    # Explicit 32KB -> 128KB linearity check on the worst-case unbroken-token pattern.
    pat = "password=a::"
    s_32k = pat * (32_768 // len(pat))
    s_128k = pat * (131_072 // len(pat))
    t0 = time.perf_counter()
    scrub_text(s_32k)
    d_32k = time.perf_counter() - t0
    t1 = time.perf_counter()
    scrub_text(s_128k)
    d_128k = time.perf_counter() - t1
    # 4x input size must scale linearly (~4x), never quadratically (~16x).
    assert d_128k < max(0.5, d_32k * 8.0), f"non-linear: 32KB={d_32k:.3f}s 128KB={d_128k:.3f}s"

    # Nested secret assignments inside unbroken/delimited non-secret spans are still caught.
    sec = "s9Km2Pq7" + "xK8wd"
    nested_cases = (
        f"foo=bar;password={sec}",
        f"x=a:password={sec}",
        "password=a::" * 50 + f"password={sec}",
        "password=self.x|" * 50 + f"password={sec}",
    )
    for payload in nested_cases:
        har, hcount = scrub_text(payload)
        tel, tcount = scrub_telemetry_text(payload)
        assert hcount >= 1 and sec not in har, (payload, har)
        assert tcount >= 1 and sec not in tel, (payload, tel)
        assert find_leaks(tel) == 0, (payload, tel)
        assert scrub_text(har) == (har, 0)
        assert scrub_telemetry_text(tel) == (tel, 0)


def test_r9_p0_triple_quotes_inside_unquoted_secrets_never_leak_tail() -> None:
    """Triple quotes inside unquoted secrets are only closing delimiters when outer_q matches."""
    sec = "Tr0ub4dor" + "3xQ9z"
    leak_cases = (
        f"password=ab'''/{sec}",
        f'password=ab"""/{sec}',
        f"password=ab'''.{sec}",
        f"password: ab'''/{sec}",
        f'x = """\npassword=ab\'\'\'/{sec}\n"""',
        f"x = '''\npassword=ab\"\"\"/{sec}\n'''",
        f'x = """\npassword=ab\\"""/{sec}\n"""',
    )
    for payload in leak_cases:
        har, hcount = scrub_text(payload)
        tel, tcount = scrub_telemetry_text(payload)
        assert hcount == 1 and sec not in har, (payload, har)
        assert tcount == 1 and sec not in tel, (payload, tel)
        assert find_leaks(tel) == 0, (payload, tel)
        assert scrub_text(har) == (har, 0)
        assert scrub_telemetry_text(tel) == (tel, 0)


def test_r9_p0_json_escaped_call_defaults_and_param_expansion_preserve_valid_json() -> None:
    """JSON-escaped call defaults redact fully and ${...} never overruns an outer JSON quote."""
    sec = "Tr0ub4dor" + "3xQ9z"
    json_secret_cases = (
        json.dumps({"t": f'password=get("DB_PASS", "{sec}")'}),
        json.dumps({"t": f'password=os.getenv("DB_PASS", "{sec}")'}),
        json.dumps({"t": f'password=os.getenv("DB_PASS", default="{sec}")', "b": 1}),
        json.dumps({"t": f'password=get("DB_PASS", "a)b{sec}")', "b": 1}),
        json.dumps({"t": f'password=os.getenv("DB_PASS", "a\\"b{sec}")', "b": 1}),
        json.dumps({"t": f'password=${{DB_PASS:-"{sec}"}}', "b": 1}),
        json.dumps({"t": f'password=${{DB_PASS:-"a}}b{sec}"}}', "b": 1}),
        json.dumps({"t": f'password=${{DB_PASS:-"{sec}}}', "b": 1}),
        json.dumps({"t": f"password=${{DB_PASS:-{sec}", "b": 1}),
        json.dumps({"t": f"password=${{DB_PASS:-{sec}\\", "b": 1}),
    )
    for payload in json_secret_cases:
        har, hcount = scrub_text(payload)
        tel, tcount = scrub_telemetry_text(payload)
        assert hcount >= 1 and sec not in har, (payload, har)
        assert tcount >= 1 and sec not in tel, (payload, tel)
        assert find_leaks(tel) == 0, (payload, tel)
        assert scrub_text(har) == (har, 0)
        assert scrub_telemetry_text(tel) == (tel, 0)
        parsed_har = json.loads(har)
        parsed_tel = json.loads(tel)
        if '"b": 1' in payload:
            assert parsed_har["b"] == 1, (payload, har)
            assert parsed_tel["b"] == 1, (payload, tel)

    # Clean JSON-escaped lookups without fallback literals stay untouched.
    json_clean_cases = (
        json.dumps({"t": 'password=os.environ.get("DB_PASSWORD")'}),
        json.dumps({"t": 'password=cfg["password"]'}),
        json.dumps({"t": "password=${DB_PASS}", "b": 1}),
    )
    for sample in json_clean_cases:
        assert scrub_text(sample) == (sample, 0), sample
        assert scrub_telemetry_text(sample) == (sample, 0), sample
        assert find_leaks(sample) == 0, sample


def test_r9_p1_unmatched_triple_quote_does_not_corrupt_later_json_lines() -> None:
    """Stray unmatched triple quotes never poison quote state on subsequent lines."""
    sec = "Tr0ub4dor" + "3xQ9z"
    for stray in ('"""', "'''"):
        payload = f'odd {stray} here\n{{"cmd": "x password={sec}", "b": 1}}'
        har, hcount = scrub_text(payload)
        tel, tcount = scrub_telemetry_text(payload)
        assert hcount == 1 and sec not in har, (payload, har)
        assert tcount == 1 and sec not in tel, (payload, tel)
        assert find_leaks(tel) == 0, (payload, tel)
        assert json.loads(har.splitlines()[1]) == {"cmd": "x [REDACTED:credential]", "b": 1}
        assert json.loads(tel.splitlines()[1]) == {
            "cmd": "x password=[REDACTED:password]",
            "b": 1,
        }
        assert scrub_text(har) == (har, 0)
        assert scrub_telemetry_text(tel) == (tel, 0)

    # Genuine multiline triple-quoted string still preserves closing delimiter and compiles.
    genuine = f'x = """\npassword={sec}"""\ny = 1'
    har_g, hc_g = scrub_text(genuine)
    tel_g, tc_g = scrub_telemetry_text(genuine)
    assert hc_g == 1 and har_g == 'x = """\n[REDACTED:credential]"""\ny = 1'
    assert tc_g == 1 and tel_g == 'x = """\npassword=[REDACTED:password]"""\ny = 1'
    compile(har_g, "<scrub_text>", "exec")
    compile(tel_g, "<scrub_telemetry_text>", "exec")
    assert find_leaks(tel_g) == 0


def test_r9_p1_mixed_colon_equals_alternation_scales_linearly() -> None:
    """Alternating `:` and `=` headers in unbroken tokens scale linearly without cache thrash."""
    builders: tuple[tuple[str, Callable[[int], str]], ...] = (
        ("self_pipe_amp", lambda k: "password:self.x|password=self.x)&" * k + "end)"),
        ("colon_amp_single_close", lambda k: "password:a::&password=None)&" * k + ")"),
        ("colon_amp_many_closes", lambda k: "password:a::&password=None)&" * k + ")" * k),
        ("quoted_colon_amp_mix", lambda k: 'x="' + 'password:a::"z&password=None&' * k),
    )
    for label, build in builders:
        s_2k = build(2_000)
        s_8k = build(8_000)
        for fn_name, fn in (
            ("scrub_text", scrub_text),
            ("scrub_telemetry_text", scrub_telemetry_text),
        ):
            t0 = time.perf_counter()
            fn(s_2k)
            d_2k = time.perf_counter() - t0
            t1 = time.perf_counter()
            fn(s_8k)
            d_8k = time.perf_counter() - t1
            assert d_8k < 0.8, f"{fn_name}({label}, k=8000) took {d_8k * 1000:.1f}ms"
            assert d_8k < max(0.25, d_2k * 7.0), (
                f"{fn_name}({label}) non-linear: k=2000={d_2k * 1000:.1f}ms "
                f"k=8000={d_8k * 1000:.1f}ms"
            )


def test_r10_p0_different_quote_and_escaped_quote_nesting() -> None:
    """Different-quote and escaped-quote nesting in `${...}` and f-strings redacts cleanly."""
    sec = "Tr0ub4dor" + "3xQ9z"
    secret_cases: tuple[tuple[str, str, str, bool], ...] = (
        (
            f"export C=\"password=${{DB_PASS:-'correct horse {sec}'}}\"",
            'export C="[REDACTED:credential]"',
            'export C="password=[REDACTED:password]"',
            False,
        ),
        (
            f"export C='password=${{DB_PASS:-\"correct horse {sec}\"}}'",
            "export C='[REDACTED:credential]'",
            "export C='password=[REDACTED:password]'",
            False,
        ),
        (
            f"psql \"password=${{DB_PASS:-'ab,{sec}'}} host=db\"",
            'psql "[REDACTED:credential] host=db"',
            'psql "password=[REDACTED:password] host=db"',
            False,
        ),
        (
            f"psql 'password=${{DB_PASS:-\"correct horse {sec}\"}} host=db'",
            "psql '[REDACTED:credential] host=db'",
            "psql 'password=[REDACTED:password] host=db'",
            False,
        ),
        (
            f"x = f\"password={{os.getenv('DB_PASS', '{sec}')}}\"",
            'x = f"[REDACTED:credential]"',
            'x = f"password=[REDACTED:password]"',
            True,
        ),
        (
            f'x = f\'password={{os.getenv("DB_PASS", "{sec}")}}\'',
            "x = f'[REDACTED:credential]'",
            "x = f'password=[REDACTED:password]'",
            True,
        ),
        (
            f"x = f\"password={{cfg.get('DB_PASS', default='{sec}')}} host=db\"",
            'x = f"[REDACTED:credential] host=db"',
            'x = f"password=[REDACTED:password] host=db"',
            True,
        ),
        (
            f"x = f'password={{get(\\'DB_PASS\\', \\'{sec}\\')}}'",
            "x = f'[REDACTED:credential]'",
            "x = f'password=[REDACTED:password]'",
            False,
        ),
        (
            f'x = f"password={{os.getenv(\\"DB_PASS\\", \\"{sec}\\")}} host=db"',
            'x = f"[REDACTED:credential] host=db"',
            'x = f"password=[REDACTED:password] host=db"',
            False,
        ),
    )
    for payload, exp_har, exp_tel, check_compile in secret_cases:
        har, hcount = scrub_text(payload)
        tel, tcount = scrub_telemetry_text(payload)
        assert har == exp_har and hcount == 1, (payload, har, hcount)
        assert tel == exp_tel and tcount == 1, (payload, tel, tcount)
        assert sec not in har and sec not in tel, (payload, har, tel)
        assert find_leaks(tel) == 0, (payload, tel)
        assert scrub_text(har) == (har, 0), (payload, har)
        assert scrub_telemetry_text(tel) == (tel, 0), (payload, tel)
        if check_compile:
            compile(har, "<scrub_text>", "exec")
            compile(tel, "<scrub_telemetry_text>", "exec")

    # Benign different-quote and escaped-quote f-strings stay balanced and untouched.
    benign_cases = (
        "f\"password={cfg['password']}\"",
        "f\"password={cfg['password']!r} host=db\"",
        "f\"password={outer(cfg['password'])}\"",
        'f"password={cfg[\\"password\\"]}"',
        "f'password={cfg[\"password\"]}'",
        "f'password={cfg[\"password\"]!r} host=db'",
    )
    for sample in benign_cases:
        assert scrub_text(sample) == (sample, 0), sample
        assert scrub_telemetry_text(sample) == (sample, 0), sample
        assert find_leaks(sample) == 0, sample

    # Adjacent benign and secret f-strings on one line keep outer-quote parity.
    pair_diff = (
        f"a = f\"password={{cfg['password']}}\"; "
        f"b = f\"secret={{os.getenv('API_SECRET', '{sec}')}}\""
    )
    har_p, hc_p = scrub_text(pair_diff)
    tel_p, tc_p = scrub_telemetry_text(pair_diff)
    assert (
        har_p == 'a = f"password={cfg[\'password\']}"; b = f"[REDACTED:credential]"' and hc_p == 1
    )
    assert (
        tel_p == 'a = f"password={cfg[\'password\']}"; b = f"secret=[REDACTED:password]"'
        and tc_p == 1
    )
    assert find_leaks(tel_p) == 0
    compile(har_p, "<scrub_text>", "exec")
    compile(tel_p, "<scrub_telemetry_text>", "exec")

    pair_esc = (
        f'a = f"password={{cfg[\\"password\\"]}}"; '
        f'b = f"secret={{os.getenv(\\"API_SECRET\\", \\"{sec}\\")}}"'
    )
    har_e, hc_e = scrub_text(pair_esc)
    tel_e, tc_e = scrub_telemetry_text(pair_esc)
    assert (
        har_e == 'a = f"password={cfg[\\"password\\"]}"; b = f"[REDACTED:credential]"' and hc_e == 1
    )
    assert (
        tel_e == 'a = f"password={cfg[\\"password\\"]}"; b = f"secret=[REDACTED:password]"'
        and tc_e == 1
    )
    assert find_leaks(tel_e) == 0

    # Malformed quote-after-identifier brace value is not silently skipped or corrupted.
    malformed = '"password={correct' + 'horse""}"'
    har_m, hc_m = scrub_text(malformed)
    tel_m, tc_m = scrub_telemetry_text(malformed)
    assert hc_m == 1 and "correcthorse" not in har_m, (malformed, har_m, hc_m)
    assert tc_m == 1 and "correcthorse" not in tel_m, (malformed, tel_m, tc_m)
    assert scrub_text(har_m) == (har_m, 0)
    assert scrub_telemetry_text(tel_m) == (tel_m, 0)


def test_r10_p0_repeated_nested_quote_triggers_scale_linearly() -> None:
    """Repeated quote-aware bracket scans and JSON arrays on one line remain strictly O(N)."""
    builders: tuple[tuple[str, Callable[[int], str]], ...] = (
        ("nested_unclosed_brace", lambda k: 'x="' + 'password={"a' * k + '}"'),
        ("nested_unbalanced_close", lambda k: 'x="' + 'password={a"}"' * k),
        ("nested_param_repeated", lambda k: 'x="' + "password=${A:-'a'}" * k + '"'),
        ("nested_fstr_benign", lambda k: "a=f\"password={cfg['password']}\" " * k),
        ("unclosed_outer_dq", lambda k: 'x="' + "password=abc " * k),
        (
            "nested_json_objects_unbalanced",
            lambda k: (
                "[" + ", ".join('{"o": {"a": "password={abc"}, "b": "y}"}' for _ in range(k)) + "]"
            ),
        ),
        (
            "nested_json_arrays_exp",
            lambda k: (
                "["
                + ", ".join('["password={Tr0ub4dor3xQ9z=", 1e-07, "y}"]' for _ in range(k))
                + "]"
            ),
        ),
        (
            "nested_json_paren_obj",
            lambda k: "[" + ", ".join('{"a": "password=(", "b": ")"}' for _ in range(k)) + "]",
        ),
    )
    for label, build in builders:
        s_2k = build(2_000)
        s_8k = build(8_000)
        for fn_name, fn in (
            ("scrub_text", scrub_text),
            ("scrub_telemetry_text", scrub_telemetry_text),
        ):
            t0 = time.perf_counter()
            fn(s_2k)
            d_2k = time.perf_counter() - t0
            t1 = time.perf_counter()
            fn(s_8k)
            d_8k = time.perf_counter() - t1
            assert d_8k < 0.8, f"{fn_name}({label}, k=8000) took {d_8k * 1000:.1f}ms"
            assert d_8k < max(0.25, d_2k * 7.0), (
                f"{fn_name}({label}) non-linear: k=2000={d_2k * 1000:.1f}ms "
                f"k=8000={d_8k * 1000:.1f}ms"
            )


def test_r11_json_integrity_no_corruption_or_dropped_elements() -> None:
    """All R10/R11 JSON reproducers stay valid JSON with zero dropped keys or elements."""
    sec = "Tr0ub4dor" + "3xQ9z"

    # Secret-bearing JSON payloads: must redact `sec`, preserve exact JSON structure & siblings.
    secret_json_cases: tuple[str, ...] = (
        # R11 JSON reproducers
        json.dumps([f"password={{{sec}=", 1e-07, "y}"]),
        json.dumps([f"password=get({sec}=", ")", "z"]),
        json.dumps({"a": f"password=get({sec},", ")": 1}),
        # R10 nested JSON reproducers
        json.dumps({"o": {"a": f"password={{{sec}"}, "b": "y}"}),
        json.dumps({"l": [f"password={{{sec}"], "b": "y}"}),
        json.dumps({"messages": [{"content": [f"password={{{sec}"]}, {"content": "ok}"}], "c": 1}),
        json.dumps([f"password={{{sec}", "y}", "z"]),
        json.dumps([{"a": f"password={{{sec}"}, {"b": "y}"}]),
        # Delimiter-ending and inner-single-quote adversarial JSON shapes
        json.dumps({"o": {"a": f"password={{{sec}="}, "b": "y}"}),
        json.dumps({"l": [f"password={{{sec}="], "b": "y}"}),
        json.dumps([f"password={{{sec}=", "y}", "z"]),
        json.dumps([{"a": f"password={{{sec}="}, {"b": "y}"}]),
        json.dumps({"o": {"a": f"password={{{sec} "}, "b": "y}"}),
        json.dumps({"o": {"a": f"password={{'{sec}"}, "b": "y'}"}),
        json.dumps([f"password={{'{sec}", "y'}", "z"]),
        json.dumps({"l": [f"password=get({sec}="], "b": "y)"}),
        # Blocker 3 escaped-quote JSON payloads (with and without trailing text)
        json.dumps({"t": f'password=${{DB_PASS:-"{sec}"}}', "b": 1}),
        json.dumps({"t": f'password=${{DB_PASS:-"{sec}"}} host=db', "b": 1}),
        json.dumps({"t": f'password=get("DB_PASS", "{sec}")'}),
        json.dumps({"t": f'password=os.getenv("DB_PASS", "{sec}")'}),
        # Inner single-quoted and typed-assign values inside JSON double-quoted strings
        json.dumps({"a": f"password='{sec}'", "b": 1}),
        json.dumps({"a": f"'password': '{sec}'", "b": 1}),
        json.dumps({"a": f"password: str = '{sec}'", "b": 1}),
        json.dumps({"a": f"password='{sec}", "b": "def'"}),
    )
    for payload in secret_json_cases:
        har, hcount = scrub_text(payload)
        tel, tcount = scrub_telemetry_text(payload)
        assert hcount >= 1 and sec not in har, (payload, har, hcount)
        assert tcount >= 1 and sec not in tel, (payload, tel, tcount)
        assert find_leaks(tel) == 0, (payload, tel)
        assert scrub_text(har) == (har, 0), (payload, har)
        assert scrub_telemetry_text(tel) == (tel, 0), (payload, tel)
        orig: dict[str, Any] | list[Any] = json.loads(payload)
        parsed_har: dict[str, Any] | list[Any] = json.loads(har)
        parsed_tel: dict[str, Any] | list[Any] = json.loads(tel)
        if isinstance(orig, dict):
            assert isinstance(parsed_har, dict) and isinstance(parsed_tel, dict)
            assert parsed_har.keys() == orig.keys(), (payload, parsed_har)
            assert parsed_tel.keys() == orig.keys(), (payload, parsed_tel)
            for key in ("b", "c", ")"):
                if key in orig:
                    assert parsed_har[key] == orig[key], (payload, parsed_har)
                    assert parsed_tel[key] == orig[key], (payload, parsed_tel)
            if "messages" in orig:
                assert parsed_har["messages"][1] == orig["messages"][1], (payload, parsed_har)
                assert parsed_tel["messages"][1] == orig["messages"][1], (payload, parsed_tel)
        else:
            assert isinstance(parsed_har, list) and isinstance(parsed_tel, list)
            assert len(parsed_har) == len(orig), (payload, parsed_har)
            assert len(parsed_tel) == len(orig), (payload, parsed_tel)
            assert parsed_har[1:] == orig[1:], (payload, parsed_har)
            assert parsed_tel[1:] == orig[1:], (payload, parsed_tel)

    # Non-secret / structural JSON boundary payloads: zero corruption, zero dropped keys/elements.
    structural_json_cases: tuple[str, ...] = (
        json.dumps({"a": "password=(", "b": ")"}),
        json.dumps(["password=(", ")"]),
        json.dumps(["password=(", ")", "z"]),
        json.dumps({"a": "password=", "b": "hello"}),
        json.dumps(["password=", "hello"]),
        json.dumps({"a": "password=b", "b": "hello"}),
    )
    for payload in structural_json_cases:
        orig_s: dict[str, Any] | list[Any] = json.loads(payload)
        for fn_name, fn in (
            ("scrub_text", scrub_text),
            ("scrub_telemetry_text", scrub_telemetry_text),
        ):
            out, _ = fn(payload)
            parsed: dict[str, Any] | list[Any] = json.loads(out)
            if isinstance(orig_s, dict):
                assert isinstance(parsed, dict), (fn_name, payload, out)
                assert parsed.keys() == orig_s.keys(), (fn_name, payload, out)
                assert parsed["b"] == orig_s["b"], (fn_name, payload, out)
            else:
                assert isinstance(parsed, list), (fn_name, payload, out)
                assert len(parsed) == len(orig_s), (fn_name, payload, out)
                assert parsed[1:] == orig_s[1:], (fn_name, payload, out)
            assert fn(out) == (out, 0), (fn_name, payload, out)


def test_inverted_outer_quote_parity_scrubs_quoted_secrets() -> None:
    """Inverted outer-quote parity must not skip quoted secrets when outer_limit == val_pos."""
    sec = "Sup3rS3cretInvPar99"
    inverted_cases: tuple[str, ...] = (
        f'echo "line one\nline two!" ; export PASSWORD="{sec}"',
        f"INSERT 'a\nb.', password='{sec}';",
        f"# since the '90s password='{sec}'",
        f'echo \\"hi\\" ; PASSWORD="{sec}"',
        f'{{\\"u\\": 1}} password="{sec}"',
        f'...end of msg.", "password": "{sec}", "b": 1}}',
        f"curl -d 'password='\"{sec}\"",
    )
    for payload in inverted_cases:
        har, hcount = scrub_text(payload)
        tel, tcount = scrub_telemetry_text(payload)
        assert hcount >= 1 and sec not in har, (payload, har, hcount)
        assert tcount >= 1 and sec not in tel, (payload, tel, tcount)
        assert find_leaks(tel) == 0, (payload, tel)
        assert scrub_text(har) == (har, 0), (payload, har)
        assert scrub_telemetry_text(tel) == (tel, 0), (payload, tel)

    # Trailing JSON fragment sibling key remains intact after inverted-parity redaction.
    json_frag = inverted_cases[5]
    assert ', "b": 1}' in scrub_text(json_frag)[0]
    assert ', "b": 1}' in scrub_telemetry_text(json_frag)[0]

    # Indented/spaced JSON with empty password value still preserves valid JSON and all keys.
    spaced_json_cases: tuple[str, ...] = (
        '{"a": "password=" , "b": 1}',
        '{"a": "password="}',
        '["password="]',
        json.dumps({"a": "password=", "b": "hello"}, indent=2),
    )
    for payload in spaced_json_cases:
        orig_j: dict[str, Any] | list[Any] = json.loads(payload)
        for fn_name, fn in (
            ("scrub_text", scrub_text),
            ("scrub_telemetry_text", scrub_telemetry_text),
        ):
            out, _ = fn(payload)
            parsed: dict[str, Any] | list[Any] = json.loads(out)
            if isinstance(orig_j, dict):
                assert isinstance(parsed, dict), (fn_name, payload, out)
                assert parsed.keys() == orig_j.keys(), (fn_name, payload, out)
                if "b" in orig_j:
                    assert parsed["b"] == orig_j["b"], (fn_name, payload, out)
            else:
                assert isinstance(parsed, list), (fn_name, payload, out)
                assert len(parsed) == len(orig_j), (fn_name, payload, out)
            assert fn(out) == (out, 0), (fn_name, payload, out)


def test_r14_inverted_parity_delimiter_prefixed_secrets_all_15_delims_and_7_shapes() -> None:
    """All 15 delimiter starting chars redact cleanly across all 7 inverted-parity shapes."""
    suffix = "Kq7Zx9Lm" + "2Wv8Rt4"
    delims = ("+", "/", ".", "%", "&", "<", ">", "[", "]", "|", ")", ":", ";", ",", "}")
    for delim in delims:
        sec = delim + suffix
        shapes: tuple[str, ...] = (
            f'echo "line one\nline two!" ; export PASSWORD="{sec}"',
            f"INSERT 'a\nb.', password='{sec}';",
            f"# since the '90s password='{sec}'",
            f'echo \\"hi\\" ; PASSWORD="{sec}"',
            f'{{\\"u\\": 1}} password="{sec}"',
            f'...end of msg.", "password": "{sec}", "b": 1}}',
            f"curl -d 'password='\"{sec}\"",
        )
        for shape_idx, payload in enumerate(shapes, start=1):
            har, hcount = scrub_text(payload)
            tel, tcount = scrub_telemetry_text(payload)
            assert hcount >= 1 and sec not in har and suffix not in har, (
                delim,
                shape_idx,
                payload,
                har,
                hcount,
            )
            assert tcount >= 1 and sec not in tel and suffix not in tel, (
                delim,
                shape_idx,
                payload,
                tel,
                tcount,
            )
            assert find_leaks(tel) == 0, (delim, shape_idx, payload, tel)
            assert scrub_text(har) == (har, 0), (delim, shape_idx, payload, har)
            assert scrub_telemetry_text(tel) == (tel, 0), (delim, shape_idx, payload, tel)
            if shape_idx == 6:
                assert ', "b": 1}' in har, (delim, har)
                assert ', "b": 1}' in tel, (delim, tel)


def test_r14_json_inter_string_separator_and_code_integrity() -> None:
    """JSON inter-string separators and code expressions remain intact without false redaction."""
    json_cases: tuple[str, ...] = (
        '{"a": "password=", "b": "hello"}',
        '{"a":"password=","b":1}',
        '["password=", 123, ",x"]',
        '[{"a":"password="}, 1, ",x"]',
        '{"a": "password=" , "b": 1}',
        '{"a": "password=(", "b": ")"}',
    )
    for payload in json_cases:
        orig: dict[str, Any] | list[Any] = json.loads(payload)
        for fn_name, fn in (
            ("scrub_text", scrub_text),
            ("scrub_telemetry_text", scrub_telemetry_text),
        ):
            out, _ = fn(payload)
            parsed: dict[str, Any] | list[Any] = json.loads(out)
            if isinstance(orig, dict):
                assert isinstance(parsed, dict), (fn_name, payload, out)
                assert parsed.keys() == orig.keys(), (fn_name, payload, out)
                assert parsed["b"] == orig["b"], (fn_name, payload, out)
            else:
                assert isinstance(parsed, list), (fn_name, payload, out)
                assert len(parsed) == len(orig), (fn_name, payload, out)
                assert parsed[1:] == orig[1:], (fn_name, payload, out)
            assert fn(out) == (out, 0), (fn_name, payload, out)

    code_sample = 'run("password="+x, "y")'
    assert scrub_text(code_sample) == (code_sample, 0)
    assert scrub_telemetry_text(code_sample) == (code_sample, 0)


def test_issue198_json_first_leaf_scrubbing_and_edge_cases() -> None:
    """Valid JSON/JSONL documents scrub leaves independently without corrupting structure."""
    sec = "Tr0ub4dor" + "3xQ9z"

    # Previously tricky JSON reproducers: exponent floats, `)` keys/elements, nested shapes.
    tricky_cases: tuple[str, ...] = (
        json.dumps([f"password={{{sec}=", 1e-07, "y}"]),
        json.dumps([f"password=get({sec}=", ")", "z"]),
        json.dumps({"a": f"password=get({sec},", ")": 1}),
        json.dumps({"o": {"a": f"password={{{sec}="}, "b": "y}", "c": [1, 1e-07, ")"]}),
        json.dumps({"a": f'password="{sec}"', "b": 'quote\\"kept', "c": 1}),
        json.dumps({"content": f"a\nPASSWORD={sec}"}),
        json.dumps({"content": f"a\nPASSWORD={sec}", "ok": True}),
        json.dumps({"a": f'f"password={{os.getenv("DB_PASS", "{sec}")}}"', "b": 1}),
        json.dumps({"sh": f'psql "password=${{DB_PASS:-"{sec}"}} host=db"', "b": 1}),
    )
    for payload in tricky_cases:
        orig: dict[str, Any] | list[Any] = json.loads(payload)
        for fn_name, fn in (
            ("scrub_text", scrub_text),
            ("scrub_telemetry_text", scrub_telemetry_text),
        ):
            out, cnt = fn(payload)
            assert cnt >= 1 and sec not in out, (fn_name, payload, out)
            parsed: dict[str, Any] | list[Any] = json.loads(out)
            if isinstance(orig, dict):
                assert isinstance(parsed, dict) and parsed.keys() == orig.keys(), (
                    fn_name,
                    payload,
                    out,
                )
                for keep in ("b", "c", ")", "ok"):
                    if keep in orig:
                        assert parsed[keep] == orig[keep], (fn_name, payload, out)
            else:
                assert isinstance(parsed, list) and len(parsed) == len(orig), (
                    fn_name,
                    payload,
                    out,
                )
                assert parsed[1:] == orig[1:], (fn_name, payload, out)
            assert fn(out) == (out, 0), (fn_name, payload, out)

    # R14 Note 1: escaped newline immediately before unquoted credential stays valid JSON.
    esc_nl = json.dumps({"content": f"a\nPASSWORD={sec}"})
    har_nl, hc_nl = scrub_text(esc_nl)
    tel_nl, tc_nl = scrub_telemetry_text(esc_nl)
    assert hc_nl == 1 and json.loads(har_nl) == {"content": "a\n[REDACTED:credential]"}
    assert tc_nl == 1 and json.loads(tel_nl) == {"content": "a\nPASSWORD=[REDACTED:password]"}

    # Key-value secret scrubbing, Authorization headers, URLs, numeric PINs, and key PII.
    kv_cases: tuple[tuple[str, str, str, str], ...] = (
        (
            json.dumps({"password": sec, "ok": 1}),
            sec,
            "[REDACTED:credential]",
            "[REDACTED:password]",
        ),
        (
            json.dumps({"Authorization": f"Bearer {sec}"}),
            sec,
            "[REDACTED:bearer_token]",
            "[REDACTED:bearer_token]",
        ),
        (
            json.dumps({"Authorization": f"Basic {sec}"}),
            sec,
            "[REDACTED:credential]",
            "[REDACTED:credential]",
        ),
        (
            json.dumps({"api_key": _KEY, "model": "qwen-32b"}),
            _KEY,
            "[REDACTED:api_key]",
            "[REDACTED:api_key]",
        ),
        (
            json.dumps({"password": f"{_KEY} {sec}"}),
            sec,
            "[REDACTED:credential]",
            "[REDACTED:password]",
        ),
        (
            json.dumps({"password": 84629175}),
            "84629175",
            "[REDACTED:credential]",
            "[REDACTED:password]",
        ),
    )
    for payload, probe, exp_har_val, exp_tel_val in kv_cases:
        har, hcount = scrub_text(payload)
        tel, tcount = scrub_telemetry_text(payload)
        assert hcount >= 1 and probe not in har, (payload, har)
        assert tcount >= 1 and probe not in tel, (payload, tel)
        parsed_har = json.loads(har)
        parsed_tel = json.loads(tel)
        first_key = next(iter(parsed_har))
        assert parsed_har[first_key] == exp_har_val, (payload, parsed_har)
        assert parsed_tel[first_key] == exp_tel_val, (payload, parsed_tel)
        assert scrub_text(har) == (har, 0)
        assert scrub_telemetry_text(tel) == (tel, 0)
        assert find_leaks(tel) == 0

    url_json = json.dumps({"url": f"https://admin:{sec}@db.example.com/app"})
    assert json.loads(scrub_text(url_json)[0]) == {
        "url": "https://[REDACTED:credential]@db.example.com/app"
    }
    assert json.loads(scrub_telemetry_text(url_json)[0]) == {
        "url": "https://[REDACTED:credential]@db.example.com/app"
    }

    # Duplicate keys, exotic numbers, lone UTF-16 surrogates, non-ASCII, and NaN/Infinity fallback.
    dup_json = '{"a": "x", "a": "password=' + sec + '"}'
    har_dup, hc_dup = scrub_text(dup_json)
    assert hc_dup == 1 and sec not in har_dup
    assert json.loads(har_dup, object_pairs_hook=list) == [
        ("a", "x"),
        ("a", "[REDACTED:credential]"),
    ]
    assert scrub_text(har_dup) == (har_dup, 0)

    exotic_json = (
        '{"huge": 1e1000, "neg0": -0.0, "exp": 1e-07, "sur": "\\uD800", '
        '"utf8": "café", "password": "' + sec + '"}'
    )
    for fn in (scrub_text, scrub_telemetry_text):
        out_e, cnt_e = fn(exotic_json)
        assert cnt_e == 1 and sec not in out_e
        out_e.encode("utf-8")
        parsed_e = json.loads(out_e, parse_float=str, parse_int=str)
        assert parsed_e["huge"] == "1e1000"
        assert parsed_e["neg0"] == "-0.0"
        assert parsed_e["exp"] == "1e-07"
        assert parsed_e["utf8"] == "café"
        assert fn(out_e) == (out_e, 0)

    nan_payload = '{"a": NaN, "b": Infinity, "c": -Infinity, "password": "' + sec + '"}'
    for fn in (scrub_text, scrub_telemetry_text):
        out_n, cnt_n = fn(nan_payload)
        assert cnt_n == 1 and sec not in out_n and "NaN" in out_n and "Infinity" in out_n
        assert fn(out_n) == (out_n, 0)

    # Multi-layer nested JSON-in-JSON (10 layers) and deep array nesting (no RecursionError).
    nested = json.dumps({"password": sec, "keep": 1e-07})
    for _ in range(10):
        nested = json.dumps({"inner": nested, "ok": True})
    for fn in (scrub_text, scrub_telemetry_text):
        out_nest, cnt_nest = fn(nested)
        assert cnt_nest == 1 and sec not in out_nest
        cur: Any = json.loads(out_nest)
        for _ in range(10):
            assert cur["ok"] is True
            cur = json.loads(cur["inner"])
        assert cur["keep"] == 1e-07
        assert fn(out_nest) == (out_nest, 0)

    deep_arr = "[" * 250 + f'"password={sec}"' + "]" * 250
    deep_over_limit = "[" * 1500 + f'"password={sec}"' + "]" * 1500
    for payload_d, check_json in ((deep_arr, True), (deep_over_limit, False)):
        for fn in (scrub_text, scrub_telemetry_text):
            out_d, cnt_d = fn(payload_d)
            assert cnt_d == 1 and sec not in out_d
            if check_json:
                json.loads(out_d)
            assert fn(out_d) == (out_d, 0)

    # Extra secrets inside JSON keys, values, and numeric literals.
    donor = "DONOR_JSON_" + "SEC999"
    donor_doc = json.dumps({f"{donor}_k": "ok", "num": 12345678, "arr": [12345678, f"x {donor}_y"]})
    tel_donor, tc_donor = scrub_telemetry_text(donor_doc, extra_secrets=(donor, "12345678"))
    assert tc_donor >= 4 and donor not in tel_donor and "12345678" not in tel_donor
    parsed_donor: dict[str, Any] = json.loads(tel_donor)
    assert isinstance(parsed_donor, dict) and len(parsed_donor) == 3
    assert scrub_telemetry_text(tel_donor, extra_secrets=(donor, "12345678")) == (tel_donor, 0)

    # JSONL lines scrub independently while preserving untouched lines and line endings.
    jsonl_payload = (
        '{"clean": 1, "keep": "exact"}\r\n'
        "\r\n"
        + json.dumps([f"password={{{sec}=", 1e-07, "y}"])
        + "\r\n"
        + json.dumps({"a": f"password=get({sec},", ")": 1})
        + "\r\n"
    )
    for fn in (scrub_text, scrub_telemetry_text):
        out_jl, cnt_jl = fn(jsonl_payload)
        assert cnt_jl == 2 and sec not in out_jl
        lines_jl = out_jl.splitlines(keepends=True)
        assert lines_jl[0] == '{"clean": 1, "keep": "exact"}\r\n'
        assert lines_jl[1] == "\r\n"
        assert json.loads(lines_jl[2])[1:] == [1e-07, "y}"]
        assert json.loads(lines_jl[3])[")"] == 1
        assert fn(out_jl) == (out_jl, 0)


def test_issue198_pep701_and_shell_unescaped_same_type_nested_quotes() -> None:
    """PEP 701 f-strings and shell parameter expansions with unescaped same-type nested quotes."""
    sec = "Sup3rS3cret" + "12345"

    secret_cases: tuple[tuple[str, str, str, bool], ...] = (
        # PEP 701 f-strings (double- and single-quoted, prefixes, spaces, escapes, braces).
        (
            f'x = f"password={{os.getenv("DB_PASS", "{sec}")}}"',
            'x = f"[REDACTED:credential]"',
            'x = f"password=[REDACTED:password]"',
            True,
        ),
        (
            f'x = f"password={{os.getenv("DB_PASS", "correct horse {sec}")}}"',
            'x = f"[REDACTED:credential]"',
            'x = f"password=[REDACTED:password]"',
            True,
        ),
        (
            f'x = f"password={{os.getenv("DB_PASS", "a}}b {sec}")}}"',
            'x = f"[REDACTED:credential]"',
            'x = f"password=[REDACTED:password]"',
            True,
        ),
        (
            f'x = f"password={{os.getenv("DB_PASS", "a\\"b {sec}")}}"',
            'x = f"[REDACTED:credential]"',
            'x = f"password=[REDACTED:password]"',
            True,
        ),
        (
            f'x = f"password={{os.getenv("DB_PASS", "{sec}")}} host=db"',
            'x = f"[REDACTED:credential] host=db"',
            'x = f"password=[REDACTED:password] host=db"',
            True,
        ),
        (
            f'x = f"password={{os.getenv("DB_PASS", "{sec}")}}" + after()',
            'x = f"[REDACTED:credential]" + after()',
            'x = f"password=[REDACTED:password]" + after()',
            True,
        ),
        (
            f'x = f"password={{"{sec}"}}"',
            'x = f"[REDACTED:credential]"',
            'x = f"password=[REDACTED:password]"',
            True,
        ),
        (
            f"x = f'password={{os.getenv('DB_PASS', '{sec}')}}'",
            "x = f'[REDACTED:credential]'",
            "x = f'password=[REDACTED:password]'",
            True,
        ),
        (
            f"x = f'token={{os.getenv('API_TOKEN', '{sec}')}}'",
            "x = f'[REDACTED:credential]'",
            "x = f'token=[REDACTED:password]'",
            True,
        ),
        (
            f'x = rf"password={{os.getenv("DB_PASS", "{sec}")}}"',
            'x = rf"[REDACTED:credential]"',
            'x = rf"password=[REDACTED:password]"',
            True,
        ),
        (
            f'x = f"user={{cfg["user"]}} password={{os.getenv("DB_PASS", "{sec}")}}"',
            'x = f"user={cfg["user"]} [REDACTED:credential]"',
            'x = f"user={cfg["user"]} password=[REDACTED:password]"',
            True,
        ),
        (
            f'a = f"password={{cfg["password"]}}"; b = f"secret={{os.getenv("API_SECRET", "{sec}")}}"',
            'a = f"password={cfg["password"]}"; b = f"[REDACTED:credential]"',
            'a = f"password={cfg["password"]}"; b = f"secret=[REDACTED:password]"',
            True,
        ),
        (
            f'x = f"{{connect(password="{sec}")}} token=other_{sec}"',
            'x = f"{connect([REDACTED:credential])} [REDACTED:credential]"',
            'x = f"{connect(password=[REDACTED:password])} token=[REDACTED:password]"',
            False,
        ),
        # Shell parameter expansions with unescaped nested double quotes.
        (
            f'export C="password=${{DB_PASS:-"{sec}"}}"',
            'export C="[REDACTED:credential]"',
            'export C="password=[REDACTED:password]"',
            False,
        ),
        (
            f'psql "password=${{DB_PASS:-"{sec}"}} host=db"',
            'psql "[REDACTED:credential] host=db"',
            'psql "password=[REDACTED:password] host=db"',
            False,
        ),
        (
            f'export C="password=${{DB_PASS:-"correct horse {sec}"}}"',
            'export C="[REDACTED:credential]"',
            'export C="password=[REDACTED:password]"',
            False,
        ),
        (
            f'export C="password=${{DB_PASS:-"a}}b {sec}"}}"',
            'export C="[REDACTED:credential]"',
            'export C="password=[REDACTED:password]"',
            False,
        ),
        (
            f'export C="password=${{DB_PASS:-"a\\"b {sec}"}}"',
            'export C="[REDACTED:credential]"',
            'export C="password=[REDACTED:password]"',
            False,
        ),
        (
            f'export C="password=${{DB_PASS:-"{sec}"}}"; echo ok',
            'export C="[REDACTED:credential]"; echo ok',
            'export C="password=[REDACTED:password]"; echo ok',
            False,
        ),
        (
            f'export C="user=${{DB_USER:-"alice"}} password=${{DB_PASS:-"{sec}"}}"',
            'export C="user=${DB_USER:-"alice"} [REDACTED:credential]"',
            'export C="user=${DB_USER:-"alice"} password=[REDACTED:password]"',
            False,
        ),
        # Trailing-tail edge cases: @, {, $, _, single quote, escaped \n, actual \n.
        (
            f'export C="password=${{DB_PASS:-"{sec}"}}@tail_leak"',
            'export C="[REDACTED:credential]"',
            'export C="password=[REDACTED:password]"',
            False,
        ),
        (
            f'export C="password=${{DB_PASS:-"{sec}"}}{{tail_leak}}"',
            'export C="[REDACTED:credential]"',
            'export C="password=[REDACTED:password]"',
            False,
        ),
        (
            f'export C="password=${{DB_PASS:-"{sec}"}}$TAIL_LEAK"',
            'export C="[REDACTED:credential]"',
            'export C="password=[REDACTED:password]"',
            False,
        ),
        (
            f'export C="password=${{DB_PASS:-"{sec}"}}_tail_leak"',
            'export C="[REDACTED:credential]"',
            'export C="password=[REDACTED:password]"',
            False,
        ),
        (
            f'export C="password=${{DB_PASS:-"{sec}"}}\'tail_leak"',
            'export C="[REDACTED:credential]"',
            'export C="password=[REDACTED:password]"',
            False,
        ),
        (
            f'export C="password=${{DB_PASS:-"{sec}"}}\\n"',
            'export C="[REDACTED:credential]\\n"',
            'export C="password=[REDACTED:password]\\n"',
            False,
        ),
        (
            f'export C="password=${{DB_PASS:-"{sec}"}}"\necho ok',
            'export C="[REDACTED:credential]"\necho ok',
            'export C="password=[REDACTED:password]"\necho ok',
            False,
        ),
        (
            f"export C=\"password=${{DB_PASS:-'correct horse {sec}'}}@tail_leak\"",
            'export C="[REDACTED:credential]"',
            'export C="password=[REDACTED:password]"',
            False,
        ),
        (
            f'x = f"password={{cfg["password"]}}@tail_{sec}"',
            'x = f"[REDACTED:credential]"',
            'x = f"password=[REDACTED:password]"',
            True,
        ),
        (
            f'x = f"password={{cfg["password"]}}_{sec}"',
            'x = f"[REDACTED:credential]"',
            'x = f"password=[REDACTED:password]"',
            True,
        ),
        (
            f'x = f"password={{cfg["password"]}}{{{sec}}}"',
            'x = f"[REDACTED:credential]"',
            'x = f"password=[REDACTED:password]"',
            True,
        ),
        (
            f'x = f"password={{cfg["password"]}}${sec}"',
            'x = f"[REDACTED:credential]"',
            'x = f"password=[REDACTED:password]"',
            True,
        ),
        (
            f'x = f"password={{cfg["password"]}}\'{sec}"',
            'x = f"[REDACTED:credential]"',
            'x = f"password=[REDACTED:password]"',
            True,
        ),
        (
            f'x = f"password={{os.getenv("DB_PASS", "{sec}")}}tail_leak\\n"',
            'x = f"[REDACTED:credential]\\n"',
            'x = f"password=[REDACTED:password]\\n"',
            True,
        ),
        (
            f'x = f"password={{os.getenv("DB_PASS", "{sec}")}}"\nnext_var = 1',
            'x = f"[REDACTED:credential]"\nnext_var = 1',
            'x = f"password=[REDACTED:password]"\nnext_var = 1',
            True,
        ),
    )
    for payload, exp_har, exp_tel, check_compile in secret_cases:
        har, hcount = scrub_text(payload)
        tel, tcount = scrub_telemetry_text(payload)
        assert har == exp_har and hcount >= 1, (payload, har, hcount)
        assert tel == exp_tel and tcount >= 1, (payload, tel, tcount)
        assert sec not in har and sec not in tel, (payload, har, tel)
        assert "tail_leak" not in har and "tail_leak" not in tel, (payload, har, tel)
        assert "TAIL_LEAK" not in har and "TAIL_LEAK" not in tel, (payload, har, tel)
        assert find_leaks(tel) == 0, (payload, tel)
        assert scrub_text(har) == (har, 0), (payload, har)
        assert scrub_telemetry_text(tel) == (tel, 0), (payload, tel)
        if check_compile:
            compile(har, "<scrub_text>", "exec")
            compile(tel, "<scrub_telemetry_text>", "exec")

    # Benign PEP 701 f-strings and R14 Note 3 code expressions stay untouched.
    benign_cases: tuple[str, ...] = (
        'f"password={cfg["password"]}"',
        'f"password={cfg["password"]!r} host=db"',
        'f"password={outer(cfg["password"])}"',
        "f'token={cfg['token']}'",
        "f'password={cfg['password']!r} host=db'",
        'f"password={cfg["password"]}\\n"',
        "f'password={cfg['password']}\\n'",
        'rf"password={cfg["password"]}"',
        'x = f"user={cfg["user"]} password={cfg["password"]}"',
        '"password="+quote(p)+"&user="+u',
        "['password=', 123, ',x']",
    )
    for sample in benign_cases:
        assert scrub_text(sample) == (sample, 0), sample
        assert scrub_telemetry_text(sample) == (sample, 0), sample
        assert find_leaks(sample) == 0, sample

    # R14 Note 2: all 16 delimiter start/end pairs under inverted outer-quote parity.
    suffix = "Kq7Zx9Lm" + "2Wv8Rt4"
    for d1 in (",", "}", "]", ":"):
        for d2 in ("{", "[", ":", ","):
            payload_d = f'echo \\"hi\\" ; PASSWORD="{d1}{suffix}{d2}"'
            har_d, hc_d = scrub_text(payload_d)
            tel_d, tc_d = scrub_telemetry_text(payload_d)
            assert hc_d == 1 and suffix not in har_d, (d1, d2, har_d)
            assert tc_d == 1 and suffix not in tel_d, (d1, d2, tel_d)
            assert scrub_text(har_d) == (har_d, 0)
            assert scrub_telemetry_text(tel_d) == (tel_d, 0)


def test_issue198_nested_quotes_and_jsonl_scale_linearly() -> None:
    """Pathological PEP 701, shell nested-quote, and JSONL inputs scale strictly O(N)."""
    builders: tuple[tuple[str, Callable[[int], str]], ...] = (
        ("pep701_benign", lambda k: 'a=f"password={cfg["password"]}" ' * k),
        ("pep701_secret", lambda k: 'a=f"password={os.getenv("DB_PASS", "supersecret123")}" ' * k),
        ("pep701_unclosed_braces", lambda k: 'f"' + "{a" * k + ' password=abc"'),
        (
            "shell_nested_dq_secret",
            lambda k: 'export C="password=${DB_PASS:-"supersecret123"}" ; ' * k,
        ),
        (
            "shell_nested_dq_tail",
            lambda k: 'export C="password=${DB_PASS:-"supersecret123"}@tail" ; ' * k,
        ),
        ("shell_nested_dq_unclosed", lambda k: 'x="' + 'password=${A:-"a"' * k + '}"'),
        ("jsonl_lines", lambda k: ('{"a": "password={Tr0ub4dor3xQ9z=", "b": "y}"}\n') * k),
    )
    for label, build in builders:
        s_2k = build(2_000)
        s_8k = build(8_000)
        for fn_name, fn in (
            ("scrub_text", scrub_text),
            ("scrub_telemetry_text", scrub_telemetry_text),
        ):
            t0 = time.perf_counter()
            fn(s_2k)
            d_2k = time.perf_counter() - t0
            t1 = time.perf_counter()
            fn(s_8k)
            d_8k = time.perf_counter() - t1
            assert d_8k < 1.0, f"{fn_name}({label}, k=8000) took {d_8k * 1000:.1f}ms"
            assert d_8k < max(0.25, d_2k * 7.0), (
                f"{fn_name}({label}) non-linear: k=2000={d_2k * 1000:.1f}ms "
                f"k=8000={d_8k * 1000:.1f}ms"
            )


def test_issue198_json_roundtrip_fuzz_deterministic() -> None:
    """Deterministic JSON round-trip fuzz test: zero corruptions, dropped fields, or leaks."""
    rng = random.Random(198_20261223)
    marker = "Zx9Qv4Lm" + "7Kp2Wt8"
    clean_pool = (
        ")",
        "}",
        "]",
        "y}",
        "y)",
        "z",
        "hello",
        "",
        "1e-07",
        ",x",
        "password=",
        "password=(",
        "password={",
        "password=None",
        'f"password={cfg["password"]}"',
        "f'token={cfg['token']}'",
        'password=os.environ.get("DB_PASSWORD")',
        "password=${DB_PASS}",
        "a\nb\tc",
        'quote"here',
        "slash\\here",
        "café",
    )
    keys_pool = ("a", "b", "c", ")", "}", "]", "o", "l", "msg", "content", "t", "k1", "k2")

    def rand_str(has_secret: bool) -> str:
        if not has_secret:
            return rng.choice(clean_pool)
        kind = rng.randrange(13)
        if kind == 0:
            return f"password={{{marker}="
        if kind == 1:
            return f"password=get({marker},"
        if kind == 2:
            return f"password=get({marker}="
        if kind == 3:
            return f"a\nPASSWORD={marker}"
        if kind == 4:
            return f'f"password={{os.getenv("DB_PASS", "{marker}")}}"'
        if kind == 5:
            return f'export C="password=${{DB_PASS:-"{marker}"}}"'
        if kind == 6:
            return f'psql "password=${{DB_PASS:-"{marker}"}} host=db"'
        if kind == 7:
            return f"password='{marker}"
        if kind == 8:
            return f'password=""{marker}""'
        if kind == 9:
            return f"https://admin:{marker}@db.example.com/app"
        if kind == 10:
            return f"Bearer {marker}9999"
        if kind == 11:
            return f'password=${{DB_PASS:-"{marker}"}}@tail'
        return f"f'token={{os.getenv('API_TOKEN', '{marker}')}}'"

    def rand_val(depth: int, inject_secret: bool) -> Any:
        if depth >= 3:
            if inject_secret:
                return rand_str(True)
            pick = rng.randrange(5)
            if pick == 0:
                return rand_str(False)
            if pick == 1:
                return rng.choice((0, 1, -1, 123, 1e-07, -0.0, 3.14159, 1e20))
            if pick == 2:
                return True
            if pick == 3:
                return False
            return None
        kind = rng.randrange(10)
        if kind < 4:
            n = rng.randint(1, 5)
            keys = list(dict.fromkeys(rng.choice(keys_pool) for _ in range(n)))
            sec_idx = rng.randrange(len(keys)) if inject_secret else -1
            obj: dict[str, Any] = {}
            for idx, k in enumerate(keys):
                if idx == sec_idx and rng.random() < 0.2:
                    obj["password"] = marker
                else:
                    obj[k] = rand_val(depth + 1, idx == sec_idx)
            return obj
        if kind < 8:
            n = rng.randint(1, 5)
            sec_idx = rng.randrange(n) if inject_secret else -1
            return [rand_val(depth + 1, idx == sec_idx) for idx in range(n)]
        return rand_val(3, inject_secret)

    def assert_shape_preserved(orig: Any, scrubbed: Any) -> None:
        assert type(orig) is type(scrubbed), (orig, scrubbed)
        if isinstance(orig, dict):
            orig_d = cast("dict[str, Any]", orig)
            scrub_d = cast("dict[str, Any]", scrubbed)
            assert orig_d.keys() == scrub_d.keys(), (orig_d.keys(), scrub_d.keys())
            for k in orig_d:
                assert_shape_preserved(orig_d[k], scrub_d[k])
        elif isinstance(orig, list):
            orig_l = cast("list[Any]", orig)
            scrub_l = cast("list[Any]", scrubbed)
            assert len(orig_l) == len(scrub_l), (len(orig_l), len(scrub_l))
            for a, b in zip(orig_l, scrub_l, strict=True):
                assert_shape_preserved(a, b)
        elif orig is None or isinstance(orig, (bool, int, float)):
            assert orig == scrubbed, (orig, scrubbed)

    for i in range(1_500):
        has_secret = (i % 2) == 0
        doc = rand_val(0, has_secret)
        if not isinstance(doc, (dict, list, str)):
            doc = [doc, 1e-07, "y}"] if (i % 3 == 0) else {"a": doc, ")": 1}
        raw = json.dumps(doc, ensure_ascii=(i % 4 == 0))
        for fn_name, fn in (
            ("scrub_text", scrub_text),
            ("scrub_telemetry_text", scrub_telemetry_text),
        ):
            out, cnt = fn(raw)
            parsed = json.loads(out)
            assert_shape_preserved(doc, parsed)
            if has_secret and marker in raw:
                assert marker not in out and cnt >= 1, (fn_name, raw, out)
            assert fn(out) == (out, 0), (fn_name, raw, out)


_R198_SEC = "Sup3rS3cret" + "12345"
_R198_FNS: tuple[tuple[str, Callable[[str], tuple[str, int]], str], ...] = (
    ("scrub_text", scrub_text, "[REDACTED:credential]"),
    ("scrub_telemetry_text", scrub_telemetry_text, "[REDACTED:password]"),
)


@pytest.mark.parametrize(
    "value",
    [
        f"Basic alice@example.com:{_R198_SEC}",
        f"Basic 10.0.0.1:{_R198_SEC}",
        f'OAuth oauth_token="{_R198_SEC}", oauth_signature="sig12345"',
        f"Basic\n{_R198_SEC}",
        f"Token\n{_R198_SEC}",
        "Basic /" + f"home/alice/{_R198_SEC}",
        f"Basic [REDACTED:email]:{_R198_SEC}",
    ],
)
def test_issue198_review_json_authorization_fully_redacted(value: str) -> None:
    """A partial leaf redaction or folded newline never shields the rest of the header."""
    for name, fn, _ in _R198_FNS:
        for doc in ({"Authorization": value}, {"authorization": [value]}):
            out, count = fn(json.dumps(doc))
            assert count >= 1, (name, out)
            assert _R198_SEC not in out and "sig12345" not in out, (name, out)
            assert "[REDACTED:credential]" in out, (name, out)
            assert json.loads(out).keys() == doc.keys()
            assert fn(out) == (out, 0), (name, out)


def test_issue198_review_json_authorization_extra_secrets_and_existing_tags() -> None:
    donor = "mydonor" + "123"
    payload = json.dumps({"Authorization": f"Basic {donor}:{_R198_SEC}"})
    out, count = scrub_telemetry_text(payload, extra_secrets=(donor,))
    assert count >= 1 and json.loads(out) == {"Authorization": "[REDACTED:credential]"}
    assert scrub_telemetry_text(out, extra_secrets=(donor,)) == (out, 0)

    for name, fn, _ in _R198_FNS:
        out, _count = fn(json.dumps({"Authorization": f"Bearer {_R198_SEC}"}))
        assert json.loads(out) == {"Authorization": "[REDACTED:bearer_token]"}, name
        tagged = json.dumps({"Authorization": "Basic [REDACTED:credential]"})
        assert fn(tagged) == (tagged, 0), name


def test_issue198_review_json_credential_keyed_containers_and_numbers() -> None:
    """Credential keys govern every scalar nested below them, including non-digit numbers."""
    sec = _R198_SEC
    for name, fn, tag in _R198_FNS:
        cases: tuple[tuple[str, Any], ...] = (
            (f'{{"password": ["{sec}", "other"]}}', {"password": [tag, tag]}),
            (f'{{"password": {{"raw": "{sec}"}}}}', {"password": {"raw": tag}}),
            (f'{{"api_key": ["{sec}"]}}', {"api_key": [tag]}),
            ('{"password": -123456}', {"password": tag}),
            ('{"password": 12345.67}', {"password": tag}),
            ('{"password": 10000000000.0}', {"password": tag}),
            ('{"api_key": -123456}', {"api_key": tag}),
            (
                f'{{"secret": [[{{"a": [1234.5, null, true, "", "{sec}"]}}]], "n": -1.5}}',
                {"secret": [[{"a": [tag, None, True, "", tag]}]], "n": -1.5},
            ),
        )
        for payload, expected in cases:
            out, count = fn(payload)
            assert count >= 1 and json.loads(out) == expected, (name, payload, out)
            assert fn(out) == (out, 0), (name, out)
        for clean in (
            '{"password": null}',
            '{"password": [null, true, ""]}',
            '{"password": {}}',
            '{"max_tokens": 12345.67, "usage": {"total": -123456}}',
        ):
            assert fn(clean) == (clean, 0), (name, clean)


@pytest.mark.parametrize("sep", ["\u0085", "\u2028", "\u2029"])
def test_issue198_review_jsonl_unicode_line_separators(sep: str) -> None:
    """JSONL splits on newlines only, and redacted output never emits raw line separators."""
    clean = '{"a":"A' + sep + 'B"}\r\n{"b":2}\r\n'
    dirty = '{"a":"A' + sep + 'B","password":"' + _R198_SEC + '"}\r\n{"b":2}\r\n'
    for name, fn, tag in _R198_FNS:
        assert scrub_json_text(clean, fn) == (clean, 0), name
        assert fn(clean) == (clean, 0), name
        out, count = fn(dirty)
        assert count == 1 and sep not in out and out.endswith('}\r\n{"b":2}\r\n'), (name, out)
        assert json.loads(out.split("\n")[0]) == {"a": f"A{sep}B", "password": tag}
        assert fn(out) == (out, 0), (name, out)


def test_issue198_review_jsonl_escaped_separator_is_idempotent() -> None:
    payload = '{"a": "\\u2028", "password": "' + _R198_SEC + '"}\n{"m": "password=(", "n": "y)"}'
    for name, fn, tag in _R198_FNS:
        out, count = fn(payload)
        assert count == 1, (name, out)
        assert [json.loads(line) for line in out.split("\n")] == [
            {"a": "\u2028", "password": tag},
            {"m": "password=(", "n": "y)"},
        ]
        assert fn(out) == (out, 0), (name, out)
        assert find_leaks(out) == 0, (name, out)


@pytest.mark.parametrize(
    ("payload", "tail"),
    [
        (
            f'export C="password=${{DB_PASS:-{_R198_SEC}" && echo "keep_me}}"',
            '" && echo "keep_me}"',
        ),
        (f'export C="password=${{DB_PASS:-{_R198_SEC}"&&echo "keep_me}}"', '"&&echo "keep_me}"'),
        (f'export C="password=${{DB_PASS:-{_R198_SEC}"; echo "keep_me}}"', '"; echo "keep_me}"'),
        (f'export C="password=${{DB_PASS:-{_R198_SEC}" | tee "keep_me}}"', '" | tee "keep_me}"'),
        (f'psql "password=${{DB_PASS:-{_R198_SEC}" -h "keep_me}}"', '" -h "keep_me}"'),
        ('x = f"password={cfg[0]" + "keep_me}"', '" + "keep_me}"'),
        ('x = f"password={cfg[0]", "keep_me}"', '", "keep_me}"'),
        ('x = f"password={cfg[0]" if y else "keep_me}"', '" if y else "keep_me}"'),
        ('x = f"password={" + keep_me + "}"', '" + keep_me + "}"'),
        ("x = f'password={cfg[0]' + 'keep_me}'", "' + 'keep_me}'"),
    ],
)
def test_issue198_review_unclosed_interpolation_preserves_trailing_code(
    payload: str, tail: str
) -> None:
    for name, fn, _ in _R198_FNS:
        out, count = fn(payload)
        assert count == 1 and _R198_SEC not in out, (name, out)
        assert out.endswith("]" + tail), (name, out)
        assert fn(out) == (out, 0), (name, out)


@pytest.mark.parametrize(
    ("head", "body", "tail"),
    [
        ("x = f'", 'password={os.getenv("DB_PASS", "@")}', " keep=1'"),
        ('x = f"', 'password={os.getenv("DB_PASS", "@")}', ' keep=1"'),
        ('export C="', 'password=${DB_PASS:-"@"}', ' keep=1"'),
        ("", 'password=${DB_PASS:-"@"}', " keep=1"),
        ("", 'password=get("@")', " keep=1"),
    ],
)
def test_issue198_review_long_nested_secrets_do_not_leak(head: str, body: str, tail: str) -> None:
    """Interpolated secrets beyond the 256-char fast path redact through the real closer."""
    for filler in ("A" * 260, "A" * 260 + " ", "A" * 5_000 + " "):
        payload = head + body.replace("@", filler + _R198_SEC) + tail
        assert scrub_text(payload) == (f"{head}[REDACTED:credential]{tail}", 1)
        assert scrub_telemetry_text(payload) == (
            f"{head}password=[REDACTED:password]{tail}",
            1,
        )


def test_issue198_review_literal_echo_substitution_redacted() -> None:
    sec = _R198_SEC
    for payload in (
        f'export C="password=$(echo "{sec}")"',
        f'PASSWORD=$(echo "{sec}")',
        f"PASSWORD=$(printf '%s' '{sec}' | base64 -d)",
        f"PASSWORD=$(echo -n {sec})",
    ):
        for name, fn, _ in _R198_FNS:
            out, count = fn(payload)
            assert count == 1 and sec not in out, (name, payload, out)
            assert fn(out) == (out, 0), (name, out)
    for clean in (
        'PASSWORD=$(printf "%s" "$X" | base64)',
        'PASSWORD=$(echo "$DB_PASS")',
        'PASSWORD=$(vault read "secret/foo")',
    ):
        for name, fn, _ in _R198_FNS:
            assert fn(clean) == (clean, 0), (name, clean)


@pytest.mark.parametrize(
    ("unit", "suffix"),
    [
        ('f"password={', ""),
        ('f"password={a ', "}"),
        ('f"password={os.getenv("DB", "x ', '"}' * 50),
        ('${DB_PASS:-"', ""),
        ('password=${DB_PASS:-"', "}"),
        ('password=${DB_PASS:-" a ', '"}' * 50),
        ('password=get("a ', ")"),
    ],
)
def test_issue198_review_long_unclosed_interpolations_scale_linearly(
    unit: str, suffix: str
) -> None:
    """160KB single lines of unclosed openers stay O(N) without a hard lookahead cap."""

    def best(fn: Callable[[str], tuple[str, int]], size: int) -> float:
        text = unit * (size // len(unit)) + suffix
        samples: list[float] = []
        for _ in range(2):
            start = time.perf_counter()
            fn(text)
            samples.append(time.perf_counter() - start)
        return min(samples)

    for name, fn, _ in _R198_FNS:
        small, large = best(fn, 40_000), best(fn, 160_000)
        assert large < max(0.25, small * 8.0), (name, unit, small, large)
        assert large < 3.0, (name, unit, large)


@pytest.mark.parametrize(
    ("head", "unit", "tail"),
    [
        ('\U0001f680f"', "{pwd=0 ", ""),
        ('\U0001f680"', "${pwd=0 ", ""),
        ('\U0001f680"', "pwd=(x ", "a" * 300 + '")'),
    ],
)
def test_issue198_r3_ucs4_unclosed_openers_scale_linearly(head: str, unit: str, tail: str) -> None:
    """Delimiter lookups stay amortized O(1) when the delimiter is absent or out of bounds."""

    def best(fn: Callable[[str], tuple[str, int]], size: int) -> float:
        text = head + unit * (size // len(unit)) + tail
        samples: list[float] = []
        for _ in range(2):
            start = time.perf_counter()
            fn(text)
            samples.append(time.perf_counter() - start)
        return min(samples)

    for name, fn, _ in _R198_FNS:
        t40, t160, t640 = best(fn, 40_000), best(fn, 160_000), best(fn, 640_000)
        assert t160 < max(0.25, t40 * 7.0), (name, unit, t40, t160)
        assert t640 < max(0.25, t160 * 7.0), (name, unit, t160, t640)


@pytest.mark.parametrize("sep", ["\n", " ; "])
def test_issue198_r3_matcher_budget_starvation_fails_closed(sep: str) -> None:
    """A pathological prefix never starves a later line, or the rest of its own line."""
    line1 = 'f"' + "{ " * 20 + "a" * 5000 + ' password=1 "' + "}"
    line2 = 'x = f"{"' + "B" * 300 + f' "}} password={{os.getenv("DB_PASS", "{_R198_SEC}")}}"'
    for name, fn, _ in _R198_FNS:
        out, count = fn(line1 + sep + line2)
        assert count >= 1 and _R198_SEC not in out, (name, out[-120:])
        assert fn(out) == (out, 0), name


@pytest.mark.parametrize(
    "payload",
    [
        'x = f"password={" and ".join(["a", "@"])}"',
        'x = f"password={" or ".join(["a", "@"])}"',
        'x = f"password={d.get(", key", "@")}"',
        'x = f"password={d.get("+ key", "@")}"',
        'x = f"password={os.getenv("DB_PASS", "+ @" )}"',
        'x = f"password={os.getenv("DB_PASS", " or @" + "x")}"',
        'export C="password=${DB_PASS:-pre" @"suf}"',
        'export C="password=${DB_PASS:-", @" }"',
        'x = f"password={" + @ + "}"',
        'export C="password=${DB_PASS:-pre" && "@}"',
    ],
)
def test_issue198_r3_operator_like_nested_quotes_never_leak(payload: str) -> None:
    """Operators inside a nested literal do not make it look like code between strings."""
    for name, fn, _ in _R198_FNS:
        out, count = fn(payload.replace("@", _R198_SEC))
        assert count == 1 and _R198_SEC not in out, (name, payload, out)
        assert out.endswith(']"'), (name, payload, out)
        assert fn(out) == (out, 0), (name, out)


@pytest.mark.parametrize(
    ("payload", "secret"),
    [
        ("PASSWORD=$(echo '@')", "demo%1234"),
        ("PASSWORD=$(echo '@')", "demo$1234"),
        ("PASSWORD=$(echo '@')", "demo`1234"),
        ('PASSWORD=$(echo "@")', "demo\\$1234"),
        ('export C="password=$(echo "@")"', "my%secret12345"),
        ('export C="password=$(printf "%s" "@")"', "my%secret12345"),
        ("PASSWORD=$(printf '%s' '@')", "-my%secret12345"),
    ],
)
def test_issue198_r3_echo_printf_literals_redact(payload: str, secret: str) -> None:
    for name, fn, _ in _R198_FNS:
        out, count = fn(payload.replace("@", secret))
        assert count == 1 and secret not in out, (name, payload, out)
        assert fn(out) == (out, 0), (name, out)


@pytest.mark.parametrize(
    "clean",
    [
        'export C="password=$(echo "$DB_PASS")"',
        'export C="password=$(printf "%s" "$DB_PASS")"',
        'export C="password=$(vault read "secret/foo")"',
        'PASSWORD=$(printf "%s\\n" "$X")',
        'PASSWORD=$(echo -n "${DB_PASS}")',
        "PASSWORD=$(echo `cat /run/pw`)",
    ],
)
def test_issue198_r3_echo_printf_expansions_untouched(clean: str) -> None:
    for name, fn, _ in _R198_FNS:
        assert fn(clean) == (clean, 0), (name, clean)
