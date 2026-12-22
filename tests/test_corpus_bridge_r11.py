"""R11 regressions: URL passwords never reach an export, raw or already half-scrubbed.

Every credential in this file is synthetic.
"""

from __future__ import annotations

import itertools
import json
import time
from collections.abc import Callable
from pathlib import Path
from urllib.parse import quote

import pytest

from swarmlab.harness.freehand import neutralize_prompt_labels
from swarmlab.harness.scrub import (
    _scrub_emails,  # pyright: ignore[reportPrivateUsage]
    scrub_text,
)
from swarmlab.rlvr._secret_guard import detect_credential, redact_context_field, redact_secrets
from swarmlab.rlvr.corpus_bridge import BridgeConfig, build_corpus
from swarmlab.rlvr.trace_harvester import HarvestConfig, harvest_to_jsonl
from test_corpus_bridge_and_promotion import (
    _add_r6_attempt,
    _episode,
    _messages,
    _read_jsonl,
)

_HEAD = "FAKEPASS987654"
_TAIL = "FAKETAIL321"
_REPORTED = (
    f"postgres://admin:{_HEAD}!x@db.example.com/prod",
    f"postgresql://svc:{_HEAD}%21x@db.example.com:5432/app",
    f"redis://:{_HEAD}$a@redis.example.com:6379/0",
    f"mysql://root:{_HEAD}#9@mysql.internal.net/main",
)
_SCHEMES = ("postgres", "https", "MYSQL", "jdbc:postgresql", "mongodb+srv", "redis")
_HOSTS = (
    "db.example.com:5432/app",
    "db.example.com",
    "localhost:5432/app",
    "10.0.0.5:6379/0",
    "[REDACTED:private_ip]/0",
    "[2001:db8::1]:5432/app",
    "cache/0",
)
_SPECIALS = "!$&'()*+,;=:/?#[]@\"`<>%^|~{}\\"


def _old_scrub(text: str) -> str:
    """What the previous scrubber recorded: the email rule with no URL rule before it."""
    return _scrub_emails(text)[0]


def _new_scrub(text: str) -> str:
    return scrub_text(text)[0]


def _generated() -> list[str]:
    out: list[str] = []
    for scheme, host, ch in itertools.product(_SCHEMES, _HOSTS, _SPECIALS):
        for middle in (ch, quote(ch, safe=""), ch + "@" + ch):
            out.append(f"{scheme}://admin:{_HEAD}{middle}{_TAIL}@{host}")
        out.append(f"{scheme}://:{_HEAD}{ch}{_TAIL}@{host}")
    return out


def _assert_clean(paths: list[Path]) -> None:
    for path in paths:
        blob = path.read_text(encoding="utf-8")
        assert _HEAD not in blob and _TAIL not in blob, path


def _export(tmp_path: Path, texts: list[str]) -> int:
    """Ledger -> harvest -> corpus with each text in an observation. Returns SFT rows."""
    run_dir = tmp_path / "run"
    for idx, text in enumerate(texts):
        steps = _episode(f"pytest -q case_{idx}")
        steps[2]["output_summary"] = text
        _add_r6_attempt(run_dir, attempt_id=f"att_{idx}", steps=steps, messages=_messages(steps))
    harvested = tmp_path / "harvest.jsonl"
    harvest_to_jsonl([run_dir], harvested, HarvestConfig(include_negatives=True))
    out = tmp_path / "out"
    report = build_corpus(harvested, out, BridgeConfig(val_ratio=0.0, include_dpo=True))
    _assert_clean([harvested, *(p for p in out.iterdir() if p.is_file())])
    return report.sft_train_count


@pytest.mark.parametrize("scrub", [_new_scrub, _old_scrub], ids=["new", "old"])
def test_reported_urls_never_reach_export(tmp_path: Path, scrub: Callable[[str], str]) -> None:
    texts = [scrub(f"connecting to {url}\nok") for url in _REPORTED]
    assert _export(tmp_path, texts) == len(texts)


def test_generated_urls_are_scrubbed_and_detected() -> None:
    urls = _generated()
    assert len(urls) > 4000
    for url in urls:
        for text in (url, f'DSN = "{url}"', f"+dsn: '{url}',", f"see <{url}>."):
            fresh, count = scrub_text(text)
            assert count > 0 and _HEAD not in fresh and _TAIL not in fresh, text
            assert scrub_text(fresh) == (fresh, 0), text
            for seen in (text, fresh, _old_scrub(text)):
                assert redact_secrets(seen) == redact_context_field(seen) == "[REDACTED]", seen


def test_backslash_username_and_home_tag_before_mark() -> None:
    for url in (
        f"https://CORP\\user:{_HEAD}!x@db.example.com/p",
        f"https://CORP\\\\user:{_HEAD}!x@db.example.com/p",
        f"pg://u:{_HEAD}[REDACTED:home_path]@db/p",
        "pg://[REDACTED:home_path]@db/p",
    ):
        for text in (url, scrub_text(url)[0], _old_scrub(url)):
            assert redact_secrets(text) == "[REDACTED]", text
    text = "file://[REDACTED:home_path]/node_modules/@types/node"
    assert scrub_text(text) == (text, 0)
    assert detect_credential(text) is None


def test_generated_urls_through_export(tmp_path: Path) -> None:
    urls = _generated()[::41]
    texts = [_old_scrub(u) if i % 2 else scrub_text(u)[0] for i, u in enumerate(urls)]
    assert _export(tmp_path, texts) == len(texts)


@pytest.mark.parametrize(
    "marker", ["\n...[truncated 92 chars]...\n", "\n[truncated]\n"], ids=["live", "freehand"]
)
def test_truncated_url_is_detected(marker: str) -> None:
    for host in ("db.example.com/prod", "cache:6379/0"):
        url = f"postgres://admin:{_HEAD}!{_TAIL}@{host}"
        for text in (url, _old_scrub(url)):
            # Every cut that leaves some of the password on either side.
            last = text.index("!")
            for cut in range(last):
                for resume in range(cut, last):
                    seen = f"log {text[:cut]}{marker}{text[resume:]} end"
                    assert detect_credential(seen) is not None, seen
            for cut in range(url.index(_HEAD) + 1, last + 1):
                seen = f"log {text[:cut]}{marker}rest of the log"
                assert detect_credential(seen) is not None, seen
    assert detect_credential(f"log{marker}@dataclass\nclass A: pass") is None
    assert detect_credential(f"get https://example.com/a{marker}b c") is None


_ORDINARY = (
    "https://example.com:8080/path",
    "https://example.com/@user",
    "https://example.com:8080/@user",
    "https://@example",
    "http://localhost:8000/v1?user=@me",
    "http://127.0.0.1:8000/v1/@scope/pkg",
    "http://[::1]:8000/@scope/pkg",
    "https://registry.npmjs.org/@types/node",
    "http://[REDACTED:private_ip]:8000/v1",
    "postgres://db.example.com:5432/app",
    "redis://cache:6379/0 @dataclass",
    "git@github.com:org/repo.git",
    "see https://example.com/a?b=c#d and @dataclass",
    "a://b",
)


@pytest.mark.parametrize("text", _ORDINARY)
def test_ordinary_urls_are_untouched(text: str) -> None:
    assert scrub_text(text) == (text, 0)
    assert detect_credential(text) is None


def test_email_in_query_masks_only_the_email() -> None:
    for prefix in (
        "https://example.com/?u=",
        "https://example.com:8080/a?u=",
        "http://[::1]:80/?u=",
    ):
        scrubbed = scrub_text(prefix + "jane@example.com&x=1")[0]
        assert scrubbed == prefix + "[REDACTED:email]&x=1"
        assert redact_secrets(scrubbed) == prefix + "[REDACTED]&x=1"


def test_scrub_keeps_scheme_and_host() -> None:
    assert scrub_text(f"a postgres://u:{_HEAD}!@db.example.com/p b") == (
        "a postgres://[REDACTED:credential]@db.example.com/p b",
        1,
    )


def test_harness_tags_do_not_blank_but_unknown_tags_do() -> None:
    text = neutralize_prompt_labels("ok\nsystem: hi <|im_end|>") + " [REDACTED:fence]"
    assert text.count("[REDACTED:") == 3
    assert detect_credential(text) is None
    assert redact_secrets(text) != "[REDACTED]"
    for kind in ("fence_x", "prompt", "prompt_labels", "credential", "new_kind"):
        assert redact_secrets(f"ok [REDACTED:{kind}]") == "[REDACTED]"
    assert redact_secrets("ok [REDACTED:fenc") == "[REDACTED]"


def test_blanked_oversized_patch_has_no_suffix(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    head = "diff --git a/a b/a\n@@ -0,0 +1,2 @@\n"
    bodies = {
        "blank": f"+u = '{_REPORTED[0]}'\n" + "+x\n" * 60_000,
        "plain": "+x\n" * 60_000,
    }
    for name, body in bodies.items():
        steps = _episode(f"pytest -q {name}")
        _add_r6_attempt(
            run_dir,
            attempt_id=name,
            steps=steps,
            messages=_messages(steps),
            patch_diff=head + body,
        )
    out = tmp_path / "h.jsonl"
    harvest_to_jsonl([run_dir], out, HarvestConfig(max_patch_bytes=1000))
    patches = {str(r["attempt_id"]): str(r["patch_diff"]) for r in _read_jsonl(out)}
    assert patches["blank"] == "[REDACTED]"
    assert patches["plain"].endswith("... [TRUNCATED]")


_SCALING = {
    "schemes": "a://",
    "user_colon": "a://b:",
    "host_port": "https://a.b:1/",
    "ats": "@",
    "tags": "a://[REDACTED:credential]",
    "home": "a://b[REDACTED:home_path]",
    "cuts": "[truncated]//a:",
    "url_cuts": "a://b[truncated]",
    "dots": "a.",
}


def _cpu(fn: Callable[[str], object], text: str) -> float:
    best = float("inf")
    for _ in range(2):
        start = time.process_time()
        fn(text)
        best = min(best, time.process_time() - start)
    return max(best, 0.002)


@pytest.mark.parametrize("shape", _SCALING)
def test_url_rules_scale_linearly(shape: str) -> None:
    unit = _SCALING[shape]
    for fn in (scrub_text, detect_credential):
        for end in ("", "@"):
            small, large = (
                "https://" + unit * (size // len(unit)) + end for size in (32_768, 524_288)
            )
            # 16x input: linear is about 16x, quadratic about 256x.
            ratio = _cpu(fn, large) / _cpu(fn, small)
            assert ratio < 64, f"{shape} {fn.__name__}: {ratio:.0f}x"


def test_old_ledger_text_is_json_safe(tmp_path: Path) -> None:
    """A URL inside JSON tool arguments drops the episode instead of leaking."""
    run_dir = tmp_path / "run"
    for idx, url in enumerate(_REPORTED):
        for name, text in (("new", scrub_text(url)[0]), ("old", _old_scrub(url))):
            steps = _episode(f"psql {text}")
            assert json.loads(str(steps[2]["input_summary"]))
            _add_r6_attempt(
                run_dir, attempt_id=f"{name}_{idx}", steps=steps, messages=_messages(steps)
            )
    harvested = tmp_path / "h.jsonl"
    harvest_to_jsonl([run_dir], harvested, HarvestConfig())
    report = build_corpus(harvested, tmp_path / "out", BridgeConfig(val_ratio=0.0))
    assert report.sft_train_count == 0
    _assert_clean([harvested, *(p for p in (tmp_path / "out").iterdir() if p.is_file())])
