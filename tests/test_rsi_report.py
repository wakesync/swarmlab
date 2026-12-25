"""Tests for the offline RSI report.

No writer for the RSI state files exists at ``0801e14``, so archive rows here follow the
assumed names in ``rsi_report``. Two shapes are real: the gate decision comes from
``promotion_gate`` and the Gym manifest from ``rlvr.distill.build_ablation``.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from dataclasses import replace
from html.parser import HTMLParser
from pathlib import Path
from typing import cast

import pytest

from swarmlab.rlvr.distill import build_ablation
from swarmlab.rsi import rsi_report as r
from swarmlab.rsi.promotion_gate import PromotionPolicy, evaluate_promotion

type Row = dict[str, object]
SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "export_rsi_dashboard.py"
HOSTILE = "\"'></td></script><!--<script>alert(1)</script><img src=x onerror=alert(1)>&lt;"
FAKE_KEY = "sk" + "-" + "a1B2" * 8
HOME = "/" + "home" + "/alice/state"
ROWS: list[Row] = [
    {"generation": 0, "policy_id": "p0", "score": 0.5, "cost_usd": 1.5, "verdict": "REJECT"},
    {
        "generation": 1,
        "policy_id": "p1",
        "score": 0.75,
        "incumbent_score": 0.5,
        "p_value": 0.03125,
        "held_out_passed": True,
        "promoted": True,
        "cost_usd": 2.0,
        "timestamp": "2026-12-24T10:00:00Z",
        "policy": {"max_turns": 12, "prompt": "Try harder."},
    },
]


def write_state(root: Path, rows: list[Row], **documents: Row) -> Path:
    state = root / "state"
    state.mkdir(exist_ok=True)
    (state / "archive.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    incumbent = documents.get("incumbent", {"policy_id": "p1", "score": 0.75})
    (state / "incumbent.json").write_text(json.dumps(incumbent))
    status = documents.get("status", {"state": "running", "generation": 1})
    (state / "status.json").write_text(json.dumps(status))
    return state


def one(root: Path, row: Row) -> tuple[r.Entry, list[str]]:
    report = r.build_rsi_report(write_state(root, [row]))
    return report.archive[0], [issue.problem for issue in report.issues]


class Page(HTMLParser):
    def __init__(self, text: str) -> None:
        super().__init__()
        self.tags: list[str] = []
        self.attributes: list[tuple[str, str | None]] = []
        self.words: list[str] = []
        self.rows: list[list[str]] = []
        self.in_cell = False
        self.feed(text)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.tags.append(tag)
        self.attributes += attrs
        if tag == "tr":
            self.rows.append([])
        elif tag in ("td", "th"):
            self.rows[-1].append("")
            self.in_cell = True

    def handle_endtag(self, tag: str) -> None:
        if tag in ("td", "th"):
            self.in_cell = False

    def handle_data(self, data: str) -> None:
        self.words.append(data)
        if self.in_cell:
            self.rows[-1][-1] += data

    def archive(self) -> list[dict[str, str]]:
        """Archive rows as displayed, by column title."""
        start = next(i for i, row in enumerate(self.rows) if "Held-out p-value" in row)
        head = self.rows[start]
        body = (row for row in self.rows[start + 1 :] if len(row) == len(head))
        return [dict(zip(head, row, strict=True)) for row in body]


def test_report_values(tmp_path: Path) -> None:
    report = r.build_rsi_report(write_state(tmp_path, ROWS))
    assert report.complete and not report.issues
    first, second = report.archive
    assert (first.promoted, first.held_out, first.p_value) == (False, "NOT_REPORTED", None)
    assert second.computed_delta_vs_reference == second.computed_delta_vs_previous_row == 0.25
    assert (second.p_value, second.held_out) == (0.03125, "PASS")
    assert second.computed_cumulative_cost_usd == 3.5
    assert [p.policy_id for p in report.promotions] == ["p1"]
    assert report.summary is not None
    assert report.summary.computed_cost_usd == 3.5 and report.summary.cost_is_complete
    assert "0.03125" in r.render_html(report)


def test_displayed_cells(tmp_path: Path) -> None:
    rows: list[Row] = [
        {"score": 0.75, "cost_usd": 0.004},
        {
            "score": 0.25,
            "incumbent_score": 0.75,
            "mean_delta": -0.125,
            "p_value": 0.625,
            "held_out": {"passed": False, "p_value": 0.875, "delta": -0.0625},
            "cost_usd": 0.003,
        },
    ]
    report = r.build_rsi_report(write_state(tmp_path, rows))
    assert report.archive[1].computed_delta_vs_reference == -0.5
    assert report.archive[1].computed_cumulative_cost_usd == 0.007
    first, second = Page(r.render_html(report)).archive()
    assert first["P-value"] == first["Held-out p-value"] == "not reported"
    assert first["Computed: cumulative reported cost, USD"] == "0.004"
    expected = {
        "Score": "0.25",
        "Reference score": "0.75",
        "Reported delta": "-0.125",
        "Computed: score minus reference": "-0.5",
        "Computed: score minus previous scored row": "-0.5",
        "P-value": "0.625",
        "Held-out": "FAIL",
        "Held-out delta": "-0.0625",
        "Held-out p-value": "0.875",
        "Cost, USD": "0.003",
        "Computed: cumulative reported cost, USD": "0.007",
    }
    assert {name: second[name] for name in expected} == expected


def test_missing_values_stay_missing(tmp_path: Path) -> None:
    entry, _ = one(tmp_path, {"generation": 3})
    assert entry == r.Entry(line=1, generation=3)
    report = r.build_rsi_report(tmp_path / "state")
    assert report.summary is not None and report.summary.computed_cost_usd is None
    page = r.render_html(report)
    assert "PASS</span>" not in page and "not reported" in page
    # A significant p-value is never turned into a held-out result.
    entry, _ = one(tmp_path, {"p_value": 0.001, "score": 1, "promoted": True})
    assert entry.held_out == "NOT_REPORTED"


@pytest.mark.parametrize(
    ("row", "expected"),
    [
        ({"held_out_passed": True}, "PASS"),
        ({"held_out": {"verdict": "PASS", "p_value": 0.5}}, "PASS"),
        ({"decision": {"holdout_status": "passed"}}, "PASS"),
        ({"held_out_passed": False}, "FAIL"),
        ({"held_out": "fail"}, "FAIL"),
        ({"held_out": True}, "UNCLEAR"),
        ({"held_out_passed": 1}, "UNCLEAR"),
        ({"held_out_verdict": "not a pass"}, "UNCLEAR"),
        ({"held_out_passed": True, "held_out": {"passed": False}}, "UNCLEAR"),
        ({"held_out": {"score": 0.9}}, "NOT_REPORTED"),
        ({"held_out_passed": None}, "NOT_REPORTED"),
    ],
)
def test_held_out_needs_an_explicit_result(tmp_path: Path, row: Row, expected: str) -> None:
    entry, issues = one(tmp_path, row)
    assert entry.held_out == expected
    assert bool(issues) == (expected == "UNCLEAR")


@pytest.mark.parametrize(
    ("row", "field"),
    [
        ({"p_value": 1.5}, "p_value"),
        ({"p_value": "0.01"}, "p_value"),
        ({"score": True}, "score"),
        ({"score": 10**400}, "score"),
        ({"cost_usd": -1}, "cost_usd"),
        ({"generation": 1.5}, "generation"),
        ({"score": 1, "decision": {"candidate_score": 2}}, "score"),
        ({"held_out": {"passed": True, "p_value": 7}}, "held_out_p_value"),
        ({"held_out_p_value": 0.1, "held_out": {"p_value": 0.2}}, "held_out_p_value"),
        ({"promoted": True, "verdict": "REJECT"}, "promoted"),
    ],
)
def test_unusable_numbers_are_reported_not_guessed(tmp_path: Path, row: Row, field: str) -> None:
    entry, issues = one(tmp_path, row)
    assert getattr(entry, field) is None
    assert issues


@pytest.mark.parametrize("metric", ["p_value", "delta"])
@pytest.mark.parametrize(
    "row",
    [
        {"held_out_M": 0.1, "holdout_M": 0.2, "held_out": {"M": 0.3}},
        {"held_out_M": 0.3, "held_out": {"M": 0.1}, "holdout": {"M": 0.2}},
        {"held_out_M": 0.1, "held_out": {"M": 0.3}},
        {"held_out_M": "bad", "held_out": {"M": 0.3}},
    ],
)
def test_held_out_conflict_in_either_scope(tmp_path: Path, metric: str, row: Row) -> None:
    named = cast(Row, json.loads(json.dumps(row).replace("M", metric)))
    entry, issues = one(tmp_path, named)
    assert getattr(entry, f"held_out_{metric}") is None
    assert len(issues) == 1 and issues[0].startswith(f"held_out_{metric}: ")
    agreed, issues = one(
        tmp_path, {f"held_out_{metric}": 0.3, "held_out": {metric: 0.3, "passed": True}}
    )
    assert getattr(agreed, f"held_out_{metric}") == 0.3 and not issues


@pytest.mark.parametrize("literal", ["1e-400", "-1e-400", "0.0010E-9999", "1e999"])
def test_unrepresentable_numbers_reject_the_record(tmp_path: Path, literal: str) -> None:
    state = write_state(tmp_path, [])
    row = f'{{"p_value":{literal},"cost_usd":{literal}}}\n'.encode()
    (state / "archive.jsonl").write_bytes(b'{"cost_usd":1}\n' + row)
    (state / "status.json").write_bytes(b'{"total_cost_usd":' + literal.encode() + b"}")
    report = r.build_rsi_report(state)
    assert not report.complete and report.status is None
    assert [(i.source, i.line) for i in report.issues] == [
        ("status.json", None),
        ("archive.jsonl", 2),
    ]
    assert report.summary is not None and not report.summary.cost_is_complete
    assert (report.summary.rows_read, report.summary.computed_cost_usd) == (1, 1)


def test_real_zeros_and_tiny_numbers_are_kept(tmp_path: Path) -> None:
    state = write_state(tmp_path, [])
    lines = b'{"p_value":0e-999,"cost_usd":0.000}\n{"p_value":1e-300,"cost_usd":0}\n'
    (state / "archive.jsonl").write_bytes(lines)
    report = r.build_rsi_report(state)
    assert report.complete
    assert [entry.p_value for entry in report.archive] == [0, 1e-300]


def test_gate_verdict_wins_over_run_status(tmp_path: Path) -> None:
    entry, _ = one(tmp_path, {"status": "completed", "decision": {"verdict": "REJECT"}})
    assert (entry.decision, entry.promoted) == ("REJECT", False)
    entry, _ = one(tmp_path, {"status": "completed", "gate": {"outcome": "PROMOTE"}})
    assert (entry.decision, entry.promoted) == ("PROMOTE", True)
    entry, _ = one(tmp_path, {"status": "rejected"})
    assert (entry.decision, entry.promoted) == ("rejected", False)


@pytest.mark.parametrize(
    ("first", "second", "promoted"),
    [
        ("PROMOTE", "REJECT", None),
        ("REJECT", "PROMOTE", None),
        ("INSUFFICIENT_DATA", "REJECT", False),
        ("REJECT", "INSUFFICIENT_DATA", False),
    ],
)
def test_conflicting_verdicts_give_no_decision(
    tmp_path: Path, first: str, second: str, promoted: bool | None
) -> None:
    row: Row = {"status": "completed", "verdict": first, "decision": {"verdict": second}}
    state = write_state(tmp_path, [row], incumbent=row)
    report = r.build_rsi_report(state)
    assert not report.complete and not report.promotions
    for entry in (report.archive[0], report.incumbent):
        assert entry is not None
        assert (entry.decision, entry.promoted) == (None, promoted)
    problem = "decision: conflicting values, shown as not reported"
    sources = [i.source for i in report.issues if i.problem == problem]
    assert sorted(sources) == ["archive.jsonl", "incumbent.json"]
    assert Page(r.render_html(report)).archive()[0]["Decision"] == "not reported"


def test_agreeing_verdicts_stay_visible(tmp_path: Path) -> None:
    for verdict, promoted in (("PROMOTE", True), ("REJECT", False), ("INSUFFICIENT_DATA", False)):
        entry, issues = one(tmp_path, {"verdict": verdict, "gate": {"verdict": verdict.lower()}})
        assert (entry.decision, entry.promoted, issues) == (verdict, promoted, [])
    # A disagreeing flag is its own problem and does not hide the verdict.
    entry, issues = one(tmp_path, {"verdict": "REJECT", "promoted": True})
    assert (entry.decision, entry.promoted) == ("REJECT", None)
    assert issues == ["promoted: conflicting values, shown as not reported"]


def test_other_decision_labels(tmp_path: Path) -> None:
    entry, issues = one(tmp_path, {"outcome": "finished", "gate": {"verdict": "REJECT"}})
    assert entry.decision == "REJECT" and len(issues) == 1
    entry, issues = one(tmp_path, {"outcome": "finished", "gate": {"outcome": "aborted"}})
    assert entry.decision is None and len(issues) == 1
    entry, issues = one(tmp_path, {"outcome": "finished"})
    assert (entry.decision, entry.promoted, issues) == ("finished", None, [])


def test_real_promotion_decision(tmp_path: Path) -> None:
    decision = evaluate_promotion(
        {}, policy=PromotionPolicy(baseline_arm="base", candidate_arm="cand")
    ).to_dict()
    nested: Row = {"generation": 1, "decision": decision}
    for row in (nested, decision):
        entry, _ = one(tmp_path, row)
        assert (entry.policy_id, entry.decision, entry.promoted) == ("cand", "REJECT", False)
        assert (entry.p_value, entry.held_out) == (None, "NOT_REPORTED")
        assert entry.error


def test_real_gym_manifest(tmp_path: Path) -> None:
    source = tmp_path / "input"
    source.mkdir()
    events: list[str] = []
    names = ("sft_train", "unverified", "openfrontier", "held_out_repo", "held_out_harness")
    for name in names:
        shared: Row = {
            "served_model": "qwen",
            "provider_model": "qwen",
            "provider_model_verified": True,
            "rights_class": "open_weight_oss",
            "request_id": f"swr-{name}",
            "attempt_id": name,
            "episode_id": name,
        }
        turn = {"role": "assistant", "reasoning_content": "plan", "content": name}
        row: Row = {
            **shared,
            "repo_id": name,
            "harness_id": name,
            "root_attempt_id": name,
            "problem_id": name,
            "problem_family": name if name.startswith("held") else "matched",
            "witness_verified": name != "unverified",
            "token_count": 32,
            "messages": [turn],
        }
        (source / f"{name}.jsonl").write_text(json.dumps(row) + "\n")
        events.append(json.dumps({"http": 200, **shared}))
    (tmp_path / "events.jsonl").write_text("\n".join(events))
    manifest = build_ablation(source, tmp_path / "events.jsonl", tmp_path / "gym", "qwen", 7)

    path = tmp_path / "gym" / "manifest.json"
    state = write_state(tmp_path, ROWS)
    report = r.build_rsi_report(state, gym_manifest=path)
    assert report.complete and not report.unrecognized_fields
    gym = report.gym
    assert gym is not None and gym.digest_check == "match"
    assert (gym.student, gym.seed, gym.training_budget_tokens) == ("qwen", 7, 32)
    splits = cast(dict[str, Row], manifest["splits"])
    assert {s.name: s.rows for s in gym.splits} == {k: v["rows"] for k, v in splits.items()}

    path.write_text(json.dumps({**manifest, "training_budget": 64}))
    changed = r.build_rsi_report(state, gym_manifest=path)
    assert changed.gym is not None and changed.gym.digest_check == "mismatch"
    assert not changed.complete


def test_hostile_strings_are_inert(tmp_path: Path) -> None:
    fields = ("policy_id", "model", "timestamp", "verdict", "error", "policy", HOSTILE)
    row: Row = {name: HOSTILE for name in fields}
    row["policy"] = {HOSTILE: [HOSTILE]}
    state = write_state(tmp_path, [row], incumbent=row, status={**row, "state": HOSTILE})
    gym = tmp_path / "gym.json"
    gym.write_text(json.dumps({"student": HOSTILE, "splits": {HOSTILE: {"rows": 1}}}))
    report = r.build_rsi_report(state, gym_manifest=gym, title=HOSTILE)
    clean = r.build_rsi_report(write_state(tmp_path, ROWS))
    page, text = r.render_html(report), r.render_json(report)

    parsed = Page(page)
    assert set(parsed.tags) <= {
        *Page(r.render_html(clean)).tags,
        "details",
        "summary",
        "pre",
        "strong",
    }
    assert not {"script", "img", "link", "iframe", "a"} & set(parsed.tags)
    allowed = {"lang", "charset", "http-equiv", "content", "name", "class", "scope"}
    assert {name for name, _ in parsed.attributes} <= allowed
    assert HOSTILE in parsed.words
    assert "<!--" not in page
    assert not set("<>&") & set(text)
    assert json.loads(text)["archive"][0]["policy_id"] == HOSTILE


def test_csp_allows_only_the_inline_style(tmp_path: Path) -> None:
    page = r.render_html(r.build_rsi_report(write_state(tmp_path, ROWS)))
    csp = next(v for _, v in Page(page).attributes if v and v.startswith("default-src"))
    assert csp.startswith("default-src 'none'; style-src 'sha256-")
    assert "unsafe" not in csp and "http" not in csp
    assert not re.search(r"(?:src|href)=|url\(|@import|https?://", page)


def test_secrets_and_paths_are_redacted(tmp_path: Path) -> None:
    private_url = "http://" + "build-box.internal:8080/x"
    error = f"key {FAKE_KEY} in {HOME}/run.py, /srv/persist/a/b.py, -I/opt/x/y and {private_url}"
    row: Row = {
        "error": error,
        "model": FAKE_KEY,
        FAKE_KEY: 1,
        "policy": {"api_key": "plainvalue123", HOME: "C:" + "\\Users\\alice\\x"},
        "policy_id": "openai/gpt-oss-120b",
    }
    state = write_state(tmp_path, [row], incumbent=row, status={**row, "state": HOME})
    html_out, json_out = tmp_path / "r.html", tmp_path / "r.json"
    r.export_rsi_report(state, html_out=html_out, json_out=json_out, title=FAKE_KEY)
    for text in (html_out.read_text(), json_out.read_text()):
        for secret in (FAKE_KEY, "alice", "/srv", "/opt", "plainvalue123", "build-box"):
            assert secret not in text
        assert str(tmp_path) not in text
        assert "REDACTED" in text and "openai/gpt-oss-120b" in text


def test_redaction_repeats_until_stable(tmp_path: Path) -> None:
    glued = "AK" + "IA" + FAKE_KEY + HOME + ">x"
    cut_at = r.MAX_TEXT_CHARS - len(r.TRUNCATION_MARK)
    root = "/" + "root"
    cut = " " * (cut_at - len(root)) + root + "ed" + "x" * 50
    for error in (glued, cut):
        report = r.export_rsi_report(
            write_state(tmp_path, [{"error": error}]), html_out=tmp_path / "r.html"
        )
        text = report.archive[0].error
        assert text is not None and "alice" not in text and root not in text


PCT = "%2F" + "home" + "%2Falice%2Fx"
PRIVATE = [
    PCT,
    PCT.replace("%2F", "%252f"),
    "/" + "home" + "%2Falice",
    "https://example.org/cb?next=" + PCT,
    "%2F" + "root%2F.ssh",
    "C%3A%5CUsers%5Calice",
    "box.tail1234.ts.net",
    "BOX.Tail1234.TS.net.",
    "alice.internal:8080",
    "alice.lan",
    "db.alice.corp",
    "alice.local",
    "alice-mbp.office.local",
    "ssh://alice.office.home",
    "alice.office.local:5432",
    "alice.office.local:22",
    "alice.office.local:443",
    "alice.office.home:7",
    "db.alice.svc.cluster.local",
    "line\\nalice.internal",
]
HARMLESS = [
    "v1.2.internal_score",
    "swarmlab.rsi.internal.report",
    "swarmlab.sandbox.local",
    "threading.local",
    "threading.local:12",
    "swarmlab.sandbox.local:123456",
    "Path.home()",
    ".env.local",
    "settings.local.json",
    "openai/gpt-oss-120b",
    "Qwen/Qwen3.6-32B",
    "100%25 local",
    "docs%2Fhomepage%2Findex",
    "a line\n.local\n.internal",
]


@pytest.mark.parametrize("text", PRIVATE)
def test_encoded_paths_and_bare_hosts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, text: str
) -> None:
    row: Row = {"error": text, text: 1, "policy": {text: [text]}}
    state = write_state(tmp_path, [row], incumbent=row, status={"state": text, text: 1})
    page, data = tmp_path / "r.html", tmp_path / "r.json"
    r.export_rsi_report(state, html_out=page, json_out=data, title=text)
    for out in (page, data):
        written = out.read_text().lower()
        for secret in ("alice", "tail1234", ".ssh", "%2f" + "home"):
            assert secret not in written
        out.unlink()

    # The final scan must catch the same text without help from redaction.
    def keep(value: str, limit: int = 0) -> str:
        return value

    monkeypatch.setattr(r, "clean_text", keep)
    with pytest.raises(r.RsiReportLeakError):
        r.export_rsi_report(write_state(tmp_path, [{"error": text}]), html_out=page, json_out=data)
    assert not page.exists() and not data.exists()


@pytest.mark.parametrize("text", HARMLESS)
def test_harmless_text_is_kept(tmp_path: Path, text: str) -> None:
    state = write_state(tmp_path, [{"error": text, "model": text}])
    report = r.export_rsi_report(state, html_out=tmp_path / "r.html", json_out=tmp_path / "r.json")
    assert (report.archive[0].error, report.archive[0].model) == (text, text)


def test_line_breaks_in_previews_round_trip(tmp_path: Path) -> None:
    text = 'hello\n.local cache\t.internal\nthreading.local <b> "q" \\'
    policy: Row = {"prompt": text, text: [text]}
    row: Row = {"error": text, "policy": policy, "decision": {"reasons": [text]}}
    state = write_state(tmp_path, [row], incumbent=row, status={"error": [text]})
    page, data = tmp_path / "r.html", tmp_path / "r.json"
    report = r.export_rsi_report(state, html_out=page, json_out=data)
    written = json.loads(data.read_text())
    for entry in (written["archive"][0], written["incumbent"]):
        assert entry["error"] == text
        assert json.loads(entry["policy"]) == policy
    assert json.loads(written["status"]["error"]) == [text]
    assert report.archive[0].policy is not None
    assert Page(page.read_text()).archive()[0]["Policy contents"].endswith(report.archive[0].policy)


@pytest.mark.parametrize("policy", [{"a": "x\nalice.internal"}, {"x\nalice.internal": 1}])
def test_previews_are_redacted_and_scanned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, policy: Row
) -> None:
    state = write_state(tmp_path, [{"policy": policy}])
    out = tmp_path / "r.json"
    report = r.export_rsi_report(state, json_out=out)
    assert report.archive[0].policy is not None
    assert "x\\n[REDACTED:private_host]" in report.archive[0].policy
    out.unlink()

    def keep(text: str, limit: int = 0) -> str:
        return text

    monkeypatch.setattr(r, "clean_text", keep)
    with pytest.raises(r.RsiReportLeakError):
        r.export_rsi_report(state, json_out=out)
    assert not out.exists()


def test_cut_previews_are_exported_and_scanned_as_text(tmp_path: Path) -> None:
    policy: Row = {"prompt": "hello\n.local cache " * 1000, "z": "alice.internal"}
    state = write_state(tmp_path, [{"policy": policy}])
    report = r.export_rsi_report(state, html_out=tmp_path / "r.html", json_out=tmp_path / "r.json")
    preview = report.archive[0].policy
    assert preview is not None and preview.endswith(r.TRUNCATION_MARK)
    forged = replace(report, archive=(replace(report.archive[0], policy="n.internal"),))
    with pytest.raises(r.RsiReportLeakError):
        r._check_leaks(forged, r.render_json(forged), "")
    with pytest.raises(r.RsiReportLeakError):
        r._check_leaks(report, r.render_json(report), r.render_html(forged))


def test_keys_that_redact_alike_are_all_kept(tmp_path: Path) -> None:
    policy: Row = {f"user{n}@example.org": n for n in range(3)}
    entry, _ = one(tmp_path, {"policy": policy})
    assert entry.policy is not None
    kept = cast(Row, json.loads(entry.policy))
    assert sorted(cast(list[int], list(kept.values()))) == [0, 1, 2]
    assert "example" not in entry.policy


def test_leak_check_fails_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def keep(text: str, limit: int = 0) -> str:
        return text

    monkeypatch.setattr(r, "clean_text", keep)
    out = tmp_path / "r.html"
    state = write_state(tmp_path, [{"error": FAKE_KEY}])
    with pytest.raises(r.RsiReportLeakError) as caught:
        r.export_rsi_report(state, html_out=out)
    assert FAKE_KEY not in str(caught.value)
    assert not out.exists()


def test_control_and_bidi_characters_are_visible(tmp_path: Path) -> None:
    entry, _ = one(tmp_path, {"error": "a\u202eb\x00c\u200bd\ud800e\nf"})
    assert entry.error == "a\ufffdb\ufffdc\ufffdd\ufffde\nf"
    r.export_rsi_report(tmp_path / "state", html_out=tmp_path / "r.html")


def test_truncated_archive(tmp_path: Path) -> None:
    state = write_state(tmp_path, ROWS)
    lines = [
        json.dumps(ROWS[0]),
        '{"score": NaN}',
        '{"score":1,"score":2}',
        "[]",
        '{"score": 1e999}',
    ]
    (state / "archive.jsonl").write_text("\n".join([*lines, json.dumps(ROWS[1]), '{"score": 0.']))
    report = r.build_rsi_report(state)
    assert not report.complete
    assert [i.line for i in report.issues] == [2, 3, 4, 5, 7]
    assert "unterminated last line" in report.issues[-1].problem
    assert report.sources[2].state == "partial"
    assert report.summary is not None
    assert (report.summary.rows_read, report.summary.rows_skipped) == (2, 5)
    assert not report.summary.cost_is_complete
    # The skipped rows may have had scores, so no delta is drawn across them.
    assert report.archive[1].computed_delta_vs_previous_row is None
    assert "This report is incomplete" in r.render_html(report)


def test_missing_and_broken_files(tmp_path: Path) -> None:
    state = tmp_path / "state"
    state.mkdir()
    (state / "status.json").write_text('{"state": "run')
    (state / "incumbent.json").symlink_to(tmp_path / "elsewhere.json")
    report = r.build_rsi_report(state)
    assert [s.state for s in report.sources] == [
        "unreadable",
        "unreadable",
        "missing",
        "not_supplied",
    ]
    assert report.summary is None and report.status is None and report.incumbent is None
    page = r.render_html(report)
    assert "Held-out PASS" not in page and "there are no counts" in page
    with pytest.raises(r.RsiReportError):
        r.build_rsi_report(tmp_path / "absent")


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs FIFOs")
def test_fifo_does_not_block(tmp_path: Path) -> None:
    state = write_state(tmp_path, ROWS)
    (state / "status.json").unlink()
    os.mkfifo(state / "status.json")
    assert r.build_rsi_report(state).sources[0].state == "unreadable"


def test_limits_are_reported(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(r, "MAX_ROWS", 2)
    monkeypatch.setattr(r, "MAX_SCANNED_LINES", 5)
    monkeypatch.setattr(r, "MAX_LINE_BYTES", 100)
    rows: list[Row] = [{"generation": n, "promoted": True, "cost_usd": 1} for n in range(8)]
    rows[6] = {"error": "x" * 200}
    report = r.build_rsi_report(write_state(tmp_path, rows))
    assert [entry.generation for entry in report.archive] == [5, 7]
    assert [entry.line for entry in report.archive] == [6, 8]
    problems = " | ".join(issue.problem for issue in report.issues)
    for expected in ("first 3 lines", "longer than 100", "last 2 of 4 rows", "last 2 promotions"):
        assert expected in problems
    assert report.summary is not None
    assert (report.summary.promotions, report.summary.computed_cost_usd) == (4, 4)
    assert not report.summary.cost_is_complete

    monkeypatch.setattr(r, "MAX_ARCHIVE_BYTES", 10)
    assert r.build_rsi_report(tmp_path / "state").summary is None


@pytest.mark.parametrize("end", ["", "\n"])
def test_line_cap_counts_lines_not_newlines(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, end: str
) -> None:
    monkeypatch.setattr(r, "MAX_SCANNED_LINES", 5)
    state = write_state(tmp_path, [])
    archive = state / "archive.jsonl"
    archive.write_text("\n".join(['{"cost_usd":1}'] * 5) + end)
    report = r.build_rsi_report(state)
    assert report.complete and report.summary is not None
    assert (report.summary.rows_read, report.summary.cost_is_complete) == (5, True)
    archive.write_text("\n".join(['{"cost_usd":1}'] * 5 + ["{"]) + end)
    report = r.build_rsi_report(state)
    assert report.summary is not None
    assert (report.summary.rows_read, report.summary.rows_skipped) == (4, 2)
    assert report.issues[-1].line == 6
    assert ("unterminated" in report.issues[-1].problem) == (end == "")


def test_deep_nesting_and_issue_cap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    state = write_state(tmp_path, [{"score": "bad"}] * 5)
    (state / "status.json").write_text('{"a":' * 5000 + "1" + "}" * 5000)
    (state / "incumbent.json").write_text('{"a":' * 80 + "1" + "}" * 80)
    monkeypatch.setattr(r, "MAX_ISSUES", 3)
    report = r.build_rsi_report(state)
    assert report.status is None and report.incumbent is None
    assert (len(report.issues), report.issues_not_listed) == (3, 4)
    assert "7 problem(s)" in r.render_html(report)


def test_unrecognized_names_are_listed(tmp_path: Path) -> None:
    report = r.build_rsi_report(write_state(tmp_path, [{"fitness": 1}, {"fitness": 2}]))
    assert report.unrecognized_fields == (("archive.jsonl", "fitness", 2),)
    assert "Some field names were not recognized" in r.render_html(report)


def test_output_is_deterministic(tmp_path: Path) -> None:
    state = write_state(tmp_path, ROWS)
    blobs: list[tuple[bytes, bytes]] = []
    for name in ("a", "b"):
        html_out, json_out = tmp_path / name / "r.html", tmp_path / name / "r.json"
        r.export_rsi_report(state, html_out=html_out, json_out=json_out)
        blobs.append((html_out.read_bytes(), json_out.read_bytes()))
        os.utime(state / "archive.jsonl", (1, 1))
    assert blobs[0] == blobs[1]
    assert hashlib.sha256(blobs[0][1]).hexdigest().encode() in blobs[0][0]
    assert r.build_rsi_report(state).generated_at is None
    stamped = r.build_rsi_report(state, generated_at="2026-12-24T10:00:00Z")
    assert stamped.generated_at == "2026-12-24T10:00:00+00:00"
    for bad in ("yesterday", "2026-12-24T10:00:00"):
        with pytest.raises(r.RsiReportError):
            r.build_rsi_report(state, generated_at=bad)


def test_unsafe_outputs_are_refused(tmp_path: Path) -> None:
    state = write_state(tmp_path, ROWS)
    victim = tmp_path / "victim"
    victim.write_text("keep")
    link = tmp_path / "link.html"
    link.symlink_to(victim)
    real = tmp_path / "real"
    real.mkdir()
    (tmp_path / "dirlink").symlink_to(real)
    before = (state / "archive.jsonl").read_bytes()
    hidden = tmp_path / "dirlink" / ".." / "r.html"
    for out in (link, tmp_path / "dirlink" / "r.html", hidden, real, state / "archive.jsonl"):
        with pytest.raises(r.RsiReportError):
            r.export_rsi_report(state, html_out=out)
    same = tmp_path / "same"
    with pytest.raises(r.RsiReportError):
        r.export_rsi_report(state, html_out=same, json_out=same)
    with pytest.raises(r.RsiReportError):
        r.export_rsi_report(state)
    assert victim.read_text() == "keep" and not list(real.iterdir())
    assert (state / "archive.jsonl").read_bytes() == before


def test_failed_replace_keeps_the_old_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out = tmp_path / "out" / "r.html"
    out.parent.mkdir()
    out.write_text("old")

    def fail(_source: object, _target: object) -> None:
        raise OSError("disk")

    monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(r.RsiReportError):
        r.export_rsi_report(write_state(tmp_path, ROWS), html_out=out)
    assert out.read_text() == "old" and list(out.parent.iterdir()) == [out]


def test_cli(tmp_path: Path) -> None:
    state = write_state(tmp_path, ROWS)
    out = tmp_path / "r.json"

    def run(*args: str) -> subprocess.CompletedProcess[str]:
        command = [sys.executable, "-B", str(SCRIPT), *args]
        return subprocess.run(command, capture_output=True, text=True, check=False)

    done = run(str(state), "--json", str(out))
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout) == {
        "complete": True,
        "issues": 0,
        "rows_read": 2,
        "rows_skipped": 0,
    }
    assert json.loads(out.read_text())["schema_version"] == r.SCHEMA_VERSION
    assert run(str(state)).returncode == 2
    missing = run(str(tmp_path / "absent"), "--json", str(out))
    assert missing.returncode == 2 and str(tmp_path) not in missing.stderr
