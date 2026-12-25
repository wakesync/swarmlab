"""R9 regressions: multiline secret tails, linear lookahead, and rejected-trace split links.

Every credential in this file is synthetic.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import cast

import pytest

from swarmlab.harness.scrub import scrub_text
from swarmlab.rlvr._secret_guard import (
    detect_credential,
    redact_context_field,
    redact_secrets,
)
from swarmlab.rlvr.corpus_bridge import BridgeConfig, assign_dataset_split, build_corpus
from swarmlab.rlvr.trace_harvester import HarvestConfig, harvest_to_jsonl
from test_corpus_bridge_and_promotion import (
    _episode,
    _make_r5_e2e_run,
    _make_trace_dict,
    _messages,
    _read_jsonl,
)

_KEY = "sk" + "-proj-SYNTHETIC0123456789"
_TAIL = "SYNTHETIC_TAIL_SECRET_LEAK_999"

_MULTILINE_SECRETS: tuple[tuple[str, str], ...] = (
    ("assign", f'api_key = "{_KEY}"\n"{_TAIL}"'),
    ("assign_single_quote", f"api_key = '{_KEY}'\n'{_TAIL}'"),
    ("assign_crlf", f'api_key = "{_KEY}"\r\n"{_TAIL}"'),
    ("assign_diff", f'+api_key = "{_KEY}"\n+"{_TAIL}"'),
    ("assign_after_comments", f'api_key = "{_KEY}"\n\n# note\n// note\n"{_TAIL}"'),
    ("assign_many_comments", f'api_key = "{_KEY}"\n' + "# note\n" * 200 + f'"{_TAIL}"'),
    ("assign_concat_op", f'api_key = "{_KEY}"\n+ "{_TAIL}"'),
    ("assign_prefix", f'api_key = "{_KEY}"\nf"{_TAIL}"'),
    ("json_key", f'"api_key": "{_KEY}"\n"{_TAIL}"'),
    ("assign_inside_string", f'"api_key={_KEY}"\n"{_TAIL}"'),
    ("unterminated", f'api_key = "{_KEY}\n{_TAIL}"'),
    ("yaml_folded", f"api_key: {_KEY}\n  {_TAIL}"),
    ("yaml_folded_blank_lines", f"api_key: {_KEY}\n\n\n\n  {_TAIL}"),
    ("auth", f'Authorization: "Bearer {_KEY}"\n"{_TAIL}"'),
    ("auth_scheme_outside", f'Authorization: Bearer "{_KEY}"\n"{_TAIL}"'),
    ("auth_after_comment", f'Authorization: "Bearer {_KEY}"\n# note\n"{_TAIL}"'),
    ("auth_inside_string", f'"Authorization: Bearer {_KEY}"\n"{_TAIL}"'),
    ("call_default", f'k = os.getenv("API_KEY", "{_KEY}"\n    "{_TAIL}")'),
    ("tuple_pair", f'x = ("api_key", "{_KEY}"\n    "{_TAIL}")'),
    ("password_whole_match", f'password = "SYNTHETIC_HEAD"\n"{_TAIL}"'),
    ("yaml_after_indented_line", f"    mode: fast\napi_key: {_KEY}\n  {_TAIL}"),
)


def _legacy_first_line_scrub(payload: str) -> str:
    """Simulate a pre-fix ledger where only the first-line credential was redacted."""
    return payload.replace(_KEY, "[REDACTED:api_key]").replace(
        'password = "SYNTHETIC_HEAD"', "[REDACTED:credential]"
    )


@pytest.mark.parametrize(
    ("name", "payload"), _MULTILINE_SECRETS, ids=[name for name, _ in _MULTILINE_SECRETS]
)
def test_multiline_secret_tail_never_survives_scrubbing(name: str, payload: str) -> None:
    """The tail is redacted by scrub_text itself and caught on legacy half-scrubbed ledgers."""
    scrubbed, count = scrub_text(payload)
    assert count >= 1 and _TAIL not in scrubbed, name
    assert scrub_text(scrubbed) == (scrubbed, 0), name
    legacy = _legacy_first_line_scrub(payload)
    assert _TAIL in legacy, name
    for text in (payload, scrubbed, legacy):
        assert detect_credential(text) is not None, name
        assert _TAIL not in redact_secrets(text), name
        assert _TAIL not in redact_context_field(text), name
        assert detect_credential(redact_secrets(text)) is None, name


def test_multiline_secret_tail_absent_from_exported_jsonl(tmp_path: Path) -> None:
    """Scrubbed ledger -> harvest -> corpus, and direct JSONL -> corpus, never export the tail."""
    rows: list[dict[str, object]] = []
    for idx, (name, payload) in enumerate(_MULTILINE_SECRETS):
        scrubbed, _ = scrub_text(payload)
        steps = _episode(f"pytest -q case_{idx}")
        steps[2]["output_summary"] = scrubbed
        rows.append(
            _make_trace_dict(
                attempt_id=f"att_{name}",
                receipt_id=f"rcpt_{name}",
                patch_diff=f"diff --git a/a.py b/a.py\n@@ -1 +1 @@\n-0\n+{idx}\n",
                tool_trace=steps,
            )
        )
    src = tmp_path / "direct.jsonl"
    src.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    direct = build_corpus(src, tmp_path / "direct", BridgeConfig(val_ratio=0.0))
    assert direct.sft_train_count == len(rows)

    for name, payload in (_MULTILINE_SECRETS[0], _MULTILINE_SECRETS[13]):
        scrubbed, _ = scrub_text(payload)
        steps = _episode("ls")
        steps[2]["output_summary"] = scrubbed
        run_dir = tmp_path / f"run_{name}"
        _make_r5_e2e_run(run_dir, attempt_id=f"att_{name}", steps=steps, messages=_messages(steps))
        harvested = tmp_path / f"{name}.jsonl"
        harvest_to_jsonl([run_dir], harvested, HarvestConfig(min_replicates=3))
        assert _TAIL not in harvested.read_text(encoding="utf-8")
        rep = build_corpus(harvested, tmp_path / f"out_{name}", BridgeConfig(val_ratio=0.0))
        assert rep.sft_train_count == 1

    exported = sorted(tmp_path.glob("*/*.jsonl")) + sorted(tmp_path.glob("*/manifest.json"))
    assert len(exported) >= 18
    for path in exported:
        assert _TAIL not in path.read_text(encoding="utf-8"), path


def test_already_redacted_credential_blanks_field_but_pii_does_not() -> None:
    """A masked credential proves nothing about its tail, so the field is blanked."""
    for text in (
        'api_key = "[REDACTED]"\nprint("hello")',
        'Authorization: "[REDACTED]"\nAccept: text/plain',
        'k = os.getenv("API_KEY", "[REDACTED]")\n"doc"',
        'x = ("api_key", "[REDACTED]")\n"doc"',
        "log [REDACTED:api_key]",
        "log [REDACTED:some_future_kind]",
        "log [REDACTED:api_\n...[truncated 92 chars]...\nrest",
        "log [REDA\n...[truncated 92 chars]...\nrest",
    ):
        assert redact_secrets(text) == redact_context_field(text) == "[REDACTED]", text
    for kind in ("email", "home_path", "private_ip"):
        text = f'by [REDACTED:{kind}] on\n"next"\n...[truncated 92 chars]...\nend'
        expected = text.replace(f":{kind}", "")
        assert redact_secrets(text) == redact_context_field(text) == expected
        assert redact_secrets(expected) == expected


def _cpu_seconds(text: str) -> float:
    best = float("inf")
    for _ in range(2):
        start = time.process_time()
        redact_secrets(text)
        best = min(best, time.process_time() - start)
    return max(best, 0.002)


def _repeat(unit: str, size: int) -> str:
    return unit * (size // len(unit))


_SCALING_SHAPES = (
    "comment_assign",
    "comment_redacted",
    "comment_auth_redacted",
    "auth_one_line",
    "query_long_next_line",
    "quoted_then_spaces",
    # Nothing to detect below, so every scanner has to read the whole text.
    "clean_assign",
    "clean_env_default",
    "clean_field_names",
    "clean_auth_spaces",
    "clean_email_tags",
)


def _scaling_text(shape: str, size: int) -> str:
    if shape == "comment_assign":
        return _repeat('# api_key = "x"\n', size)
    if shape == "comment_redacted":
        return _repeat('# api_key = "[REDACTED]"\n', size)
    if shape == "comment_auth_redacted":
        return _repeat('# Authorization: "[REDACTED]"\n', size)
    if shape == "auth_one_line":
        return _repeat('Authorization: "v", "x": 1, ', size)
    if shape == "query_long_next_line":
        return _repeat("h?token=ab& ", size // 2) + "\n" + "z" * (size // 2)
    if shape == "clean_assign":
        return _repeat("let token = next(it);\n", size)
    if shape == "clean_env_default":
        return _repeat('os.getenv("API_KEY", "") # note\n', size)
    if shape == "clean_field_names":
        return _repeat('("api_key", "base_url", "model") ', size)
    if shape == "clean_auth_spaces":
        return "Authorization:" + " " * size
    if shape == "clean_email_tags":
        return _repeat("by [REDACTED:email] ok\n", size)
    return 'api_key = "x"' + " " * size + "z"


@pytest.mark.parametrize("shape", _SCALING_SHAPES)
def test_secret_guard_scales_linearly_to_one_mebibyte(shape: str) -> None:
    """Compare CPU growth ratios, not wall-clock limits, so a busy host does not matter."""
    kib = 1024
    if shape.startswith("clean_"):
        assert detect_credential(_scaling_text(shape, kib)) is None
    small = _cpu_seconds(_scaling_text(shape, 16 * kib))
    medium = _cpu_seconds(_scaling_text(shape, 64 * kib))
    # 4x input: linear is about 4x, quadratic about 16x. Fail before the slow 1 MiB run.
    assert medium / small < 9, f"{shape}: {small:.4f}s -> {medium:.4f}s"
    large = _cpu_seconds(_scaling_text(shape, 1024 * kib))
    # 16x input: linear is about 16x, quadratic about 256x.
    assert large / medium < 48, f"{shape}: {medium:.4f}s -> {large:.4f}s"


def _aids(prefix: str, split: str) -> list[str]:
    names = (f"{prefix}_{i}" for i in range(60))
    return [n for n in names if assign_dataset_split("p", n, val_ratio=0.5) == split]


def _row(aid: str, patch_line: str, **overrides: object) -> dict[str, object]:
    row = _make_trace_dict(
        problem_id="p",
        attempt_id=aid,
        receipt_id=f"r_{aid}",
        patch_diff=f"diff --git a/a.py b/a.py\n@@ -1 +1 @@\n-0\n+{patch_line}\n",
        tool_trace=_episode(f"pytest -q {aid}"),
    )
    row.update(
        rights_class="open_weight_oss",
        served_model="qwen",
        provider_model="qwen",
        provider_model_verified=True,
    )
    row.update(overrides)
    return row


def _export_splits(out_dir: Path) -> dict[str, str]:
    splits: dict[str, str] = {}
    for split in ("train", "val"):
        for row in _read_jsonl(out_dir / f"sft_{split}.jsonl"):
            meta = cast(dict[str, object], row["metadata"])
            splits[cast(str, meta["attempt_id"])] = split
    return splits


def _build(tmp_path: Path, label: str, rows: list[dict[str, object]]) -> dict[str, str]:
    src = tmp_path / f"{label}.jsonl"
    src.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    build_corpus(src, tmp_path / label, BridgeConfig(val_ratio=0.5))
    return _export_splits(tmp_path / label)


@pytest.mark.parametrize("quarantined", [False, True])
def test_rejected_trace_patch_links_exported_families(tmp_path: Path, quarantined: bool) -> None:
    """A(patch p) and B(patch q) join through rejected C(patch p, parent B)."""
    a, b = _aids("att", "train")[0], _aids("att", "val")[0]
    row_a, row_b = _row(a, "p"), _row(b, "q")
    row_c = _row("zz_rejected", "p", replicates=1, parent_attempt_id=b)
    if quarantined:
        row_c = _row(
            "zz_closed", "p", parent_attempt_id=b, rights_class="closed_frontier_quarantined"
        )

    # Without C the two are unrelated and do land in opposite splits.
    assert _build(tmp_path, "without_c", [row_a, row_b]) == {a: "train", b: "val"}
    fwd = _build(tmp_path, "fwd", [row_a, row_c, row_b])
    rev = _build(tmp_path, "rev", [row_b, row_c, row_a])
    assert set(fwd) == {a, b}, "C must stay rejected"
    assert len(set(fwd.values())) == 1, fwd
    assert rev == fwd


def test_duplicate_record_merges_lineage_in_either_order(tmp_path: Path) -> None:
    parent, child = _aids("att", "train")[0], _aids("att", "val")[0]
    parent_row = _row(parent, "parent")
    stale = _row(child, "child")
    fresh = _row(
        child,
        "child",
        parent_attempt_id=parent,
        root_attempt_id=parent,
        lineage_attempt_ids=[parent],
    )
    old_first = _build(tmp_path, "old_first", [stale, parent_row, fresh])
    new_first = _build(tmp_path, "new_first", [fresh, parent_row, stale])
    assert set(old_first) == {parent, child}
    assert len(set(old_first.values())) == 1, old_first
    assert new_first == old_first
    for name in ("sft_train.jsonl", "sft_val.jsonl", "rlvr_tasks.jsonl"):
        old_bytes = (tmp_path / "old_first" / name).read_bytes()
        assert old_bytes == (tmp_path / "new_first" / name).read_bytes(), name
    manifest = json.loads((tmp_path / "old_first" / "manifest.json").read_text(encoding="utf-8"))
    assert '"records_without_lineage": 1' in json.dumps(manifest)


@pytest.mark.parametrize(
    "code",
    (
        f'k = os.getenv("API_KEY") or "{_TAIL}"',
        f'k = os.environ.get("API_KEY", None) or "{_TAIL}"',
        f'k = os.environ["API_KEY"] or "{_TAIL}"',
        f'const k = process.env.API_KEY || "{_TAIL}";',
        f"const k = process.env['API_KEY'] ?? '{_TAIL}';",
        f'k = os.getenv("API_KEY") or "[REDACTED]"\n"{_TAIL}"',
    ),
)
def test_env_lookup_or_literal_fallback(code: str) -> None:
    assert detect_credential(code) is not None
    assert _TAIL not in redact_secrets(code)


def test_percent_encoded_email_and_harmless_code() -> None:
    assert scrub_text("u=jane%40example.com&x=1") == ("u=[REDACTED:email]&x=1", 1)
    assert "jane" not in redact_context_field("https://h.test/?u=jane%40example.com")
    for text in (
        "https://registry.test/%40types%2Fnode",
        "def tokenize(token: str) -> list[str]: return token.strip().split()",
        'k = os.getenv("API_KEY") or ""',
        'k = os.getenv("API_KEY") or None',
        'mode = process.env.MODE || "dev"',
    ):
        assert redact_context_field(text) == text
        assert redact_secrets(text) == text
    leak = f'def tokenize(token: str) -> list[str]: return token.strip().split("{_TAIL}")'
    assert _TAIL not in redact_secrets(leak)
