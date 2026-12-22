"""R10 regressions: any credential blanks its whole field, however the secret continues.

Every credential in this file is synthetic.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import cast

import pytest

from swarmlab.harness.scrub import scrub_text
from swarmlab.rlvr._secret_guard import detect_credential, redact_context_field, redact_secrets
from swarmlab.rlvr.corpus_bridge import BridgeConfig, build_corpus
from swarmlab.rlvr.trace_harvester import HarvestConfig, harvest_to_jsonl
from test_corpus_bridge_and_promotion import (
    _add_r6_attempt,
    _episode,
    _make_trace_dict,
    _messages,
    _read_jsonl,
)

_KEY = "sk" + "-proj-SYNTHETIC0123456789"
_TAIL = "SYNTHETIC_TAIL_SECRET_LEAK_999"
_WORD2 = "SYNTHETIC_SECOND_WORD_777"
_ARTIFACTS = (
    "sft_train.jsonl",
    "sft_val.jsonl",
    "dpo_train.jsonl",
    "dpo_val.jsonl",
    "rlvr_tasks.jsonl",
    "manifest.json",
)

_REPORTED: dict[str, str] = {
    "backslash_tuple": f'p = ("api_key", "{_KEY}" \\\n"{_TAIL}")',
    "backslash_env_or": f'k = os.getenv("API_KEY") or "{_KEY}" \\\n"{_TAIL}"',
    "backslash_env_default": f'k = os.getenv("API_KEY", "{_KEY}" \\\n"{_TAIL}")',
    "backslash_password": f'password = "HEAD" \\\n"{_TAIL}"',
    "open_password": f'password = "HEAD\n{_TAIL}"',
    "open_password_two_words": f'password = "HEAD {_WORD2}\n{_TAIL}"',
    "bare_password_indented": f"password = HEAD\n  {_TAIL}",
    "provider_call": f'client = OpenAI("{_KEY}"\n"{_TAIL}")',
    "provider_call_open": f'client = OpenAI("{_KEY}\n{_TAIL}")',
    "provider_assign": f'k = "{_KEY}"\n"{_TAIL}"',
    "bearer_custom_header": f'{{"X-Custom": "Bearer {_KEY}"\n"{_TAIL}"}}',
}


def _direct_row(idx: int, steps: list[dict[str, object]]) -> dict[str, object]:
    return _make_trace_dict(
        attempt_id=f"att_{idx}",
        receipt_id=f"rcpt_{idx}",
        patch_diff=f"diff --git a/a.py b/a.py\n@@ -1 +1 @@\n-0\n+{idx}\n",
        tool_trace=steps,
    )


def _assert_no_leak(*paths: Path) -> None:
    for path in paths:
        blob = path.read_text(encoding="utf-8")
        assert _TAIL not in blob and _WORD2 not in blob, path


@pytest.mark.parametrize("name", _REPORTED)
def test_reported_form_never_reaches_export(tmp_path: Path, name: str) -> None:
    """scrub_text -> build_corpus blanks the observation and keeps the row."""
    steps = _episode("ls")
    steps[2]["output_summary"] = scrub_text("before\n" + _REPORTED[name] + "\nafter")[0]
    src = tmp_path / "in.jsonl"
    src.write_text(json.dumps(_direct_row(0, steps)) + "\n", encoding="utf-8")
    report = build_corpus(src, tmp_path / "out", BridgeConfig(val_ratio=0.0))
    assert report.sft_train_count == 1
    _assert_no_leak(*(tmp_path / "out" / artifact for artifact in _ARTIFACTS))
    row = _read_jsonl(tmp_path / "out" / "sft_train.jsonl")[0]
    assert cast(list[dict[str, object]], row["messages"])[3]["content"] == "[REDACTED]"


def test_reported_forms_through_harvest_sft_and_dpo(tmp_path: Path) -> None:
    """Ledger -> harvest -> corpus, with the secret in an observation or a tool argument."""
    run_dir = tmp_path / "run"
    for idx, payload in enumerate(_REPORTED.values()):
        scrubbed, _ = scrub_text(payload)
        steps = _episode(f"pytest -q case_{idx}")
        steps[2]["output_summary"] = scrubbed
        _add_r6_attempt(
            run_dir,
            attempt_id=f"att_obs_{idx}",
            steps=steps,
            messages=_messages(steps),
            metric=70.0 if idx % 2 else 99.9,
        )
        steps = _episode(scrubbed)
        _add_r6_attempt(
            run_dir, attempt_id=f"att_arg_{idx}", steps=steps, messages=_messages(steps)
        )
    harvested = tmp_path / "harvest.jsonl"
    harvest_to_jsonl([run_dir], harvested, HarvestConfig(include_negatives=True))
    out = tmp_path / "out"
    report = build_corpus(harvested, out, BridgeConfig(val_ratio=0.0, include_dpo=True))
    assert report.sft_train_count == len(_REPORTED) // 2
    assert report.dpo_train_count > 0
    assert report.chat_drops_by_reason == {"redacted_target": len(_REPORTED)}
    _assert_no_leak(harvested, *(out / artifact for artifact in _ARTIFACTS))


def _generated() -> list[str]:
    """Combine credential heads, quoting, separators and line endings around one tail."""
    named = ("api_key = {}", "password = {}", '"client_secret": {}', "+DB_PASSWORD={}")
    calls = (
        'k = os.getenv("API_KEY") or {}',
        'k = os.getenv("API_KEY", {}',
        'k = os.getenv("API_KEY", \\\n {}',
        'p = ("api_key", {}',
        'p = ("api_key", (\n{}',
        "client = OpenAI({}",
        "k = {}",
        "print({}",
        'h = {{"X-Custom": {}',
    )
    quoting = ('"{}"', "'{}'", '"{}', "'{}", '"""{}', 'f"{}"', "{}")
    joins = ("\n", " \\\n", " \\\n    ", "\n\n", "\n# note\n", "\n    ", "\n+", " +\n", "\n+ ", " ")
    tails = ('"{}")', "'{}'", "{}", '{}"')
    values = (_KEY, "Bearer " + _KEY, f"HEAD {_WORD2}")
    out: list[str] = []
    combos = itertools.product(named + calls, quoting, joins, values)
    for idx, (head, quote, join, value) in enumerate(combos):
        if value.startswith("HEAD") and (head not in named or quote == "{}"):
            continue  # an unnamed ordinary word is not recognisable as a credential
        text = head.format(quote.format(value)) + join + tails[idx % len(tails)].format(_TAIL)
        out.append(text.replace("\n", "\r\n") if idx % 3 == 0 else text)
    return out


def test_generated_continuations_never_reach_export(tmp_path: Path) -> None:
    """The tail is absent from every artifact, for raw and pre-scrubbed text alike."""
    payloads = _generated()
    assert len(payloads) > 1500
    for payload in payloads:
        for text in (payload, scrub_text(payload)[0]):
            assert detect_credential(text) is not None, text
            assert redact_secrets(text) == redact_context_field(text) == "[REDACTED]", text

    # Three context positions per row, alternating raw and scrubbed text.
    texts = [p if i % 2 else scrub_text(p)[0] for i, p in enumerate(payloads)]
    rows: list[dict[str, object]] = []
    for idx in range(0, len(texts) - 2, 3):
        steps = _episode(f"pytest -q case_{idx}", task=texts[idx])
        steps[2]["output_summary"] = "log\n" + texts[idx + 1]
        steps[4]["output_summary"] = texts[idx + 2] + "\nend"
        rows.append(_direct_row(idx, steps))
    src = tmp_path / "in.jsonl"
    src.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    out = tmp_path / "out"
    report = build_corpus(src, out, BridgeConfig(val_ratio=0.2))
    assert report.sft_train_count + report.sft_val_count == len(rows)
    assert report.sft_val_count > 0
    _assert_no_leak(*(out / artifact for artifact in _ARTIFACTS))


def test_scrub_text_takes_rest_of_line_for_unclosed_quote() -> None:
    for quote in ('"', "'", '"""', "'''"):
        text = f"a = 1\npassword = {quote}HEAD {_WORD2}\nnext = 2"
        scrubbed, count = scrub_text(text)
        assert (scrubbed, count) == ("a = 1\n[REDACTED:credential]\nnext = 2", 1)
        assert scrub_text(scrubbed) == (scrubbed, 0)
    # A closed quote still ends the match.
    assert scrub_text('f(password="a b", x=1)') == ("f([REDACTED:credential], x=1)", 1)
    assert scrub_text('password = ""') == ("[REDACTED:credential]", 1)


def test_ordinary_code_and_pii_do_not_blank_the_field() -> None:
    for text in (
        "def tokenize(token: str) -> list[str]: return token.strip().split()",
        "let token = Token::new(...)",
        "let token = Token::new(kind, span);",
        "api_key = os.environ[...]",
        'api_key = os.environ["OPENAI_API_KEY"]',
        'k = os.getenv("API_KEY", "")\nprint(k)',
        'k = os.getenv("API_KEY") or ""\n# note\nprint(k)',
        '"secret":true',
        "$PWD=.",
        'FIELDS = ("api_key", "base_url", "model")',
        "Authorization:",
        "disk-throughput-bench.py",
    ):
        assert redact_context_field(text) == redact_secrets(text) == text, text
    home = "/ho" + "me/alice/src"
    expected = "Author: [REDACTED]\nat [REDACTED]/src\nlet x = 1;"
    raw = f"Author: jane@example.com\nat {home}\nlet x = 1;"
    assert redact_context_field(raw) == redact_context_field(scrub_text(raw)[0]) == expected


def test_blanked_patches_stay_in_one_split_family(tmp_path: Path) -> None:
    """Patches that cannot be compared are grouped, never spread over train and val."""
    rows: list[dict[str, object]] = []
    for idx in range(24):
        row = _direct_row(idx, _episode(f"pytest -q case_{idx}"))
        row.update(split="rlvr_negative", verdict="fail", metric=None, delta_pct=None, reward=-0.5)
        row["patch_diff"] = f'diff --git a/a b/a\n@@ -0,0 +1 @@\n+k = "{_KEY}"\n'
        rows.append(row)
    for idx in range(24, 48):
        rows.append(_direct_row(idx, _episode(f"pytest -q case_{idx}")))
    src = tmp_path / "in.jsonl"
    src.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    out = tmp_path / "out"
    build_corpus(src, out, BridgeConfig(val_ratio=0.5, include_dpo=True))
    used = [
        split
        for split in ("train", "val")
        if any("rejected_record_id" in row for row in _read_jsonl(out / f"dpo_{split}.jsonl"))
    ]
    assert len(used) == 1
