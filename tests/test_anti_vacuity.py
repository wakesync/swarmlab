"""Surface B/C anti-vacuity gating, EvidenceLevel ceilings, and ledger invariants."""

from __future__ import annotations

import json
import random
import subprocess
import sys
import time
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import cast

import pytest

from swarmlab.contracts import (
    Attempt,
    EvidenceLevel,
    LedgerStore,
    MetricDirection,
    ModelInfo,
    ProblemSpec,
    SandboxKind,
    TrajectoryRecord,
    Verdict,
    VerificationReceipt,
    VerifierSpec,
    check_ledger_invariants,
    compute_attempt_id,
    compute_receipt_id,
    max_evidence_level,
)
from swarmlab.harness.scrub import ScrubError, scrub_trajectory
from swarmlab.sandbox import (
    AntiVacuityConfig,
    ExecutionOutput,
    ExecutionRequest,
    LocalProcessBackend,
    TargetVerdict,
    Witness,
    check_static_anti_vacuity,
    check_workspace_anti_vacuity,
    evaluate_expected_targets,
    parse_target_verdicts,
    verify_attempt,
    verify_receipt_integrity,
)
from swarmlab.sandbox.anti_vacuity import (
    _CHAR_LITERAL,
    _CHEATS,
    _blank,
    _cheat_findings,
    _is_ident,
    _string_end,
    _verbatim_end,
    bound_diagnostic,
    strip_dafny_comments,
)
from swarmlab.sandbox.local import execute
from witness_signing import ACCEPT, REJECT, checker

ENSURES = "ensures r == x + 1"
SPEC_DFY = "method Inc(x: int) returns (r: int)\n  ensures r == x + 1\n{\n  r := x;\n}\n"


# Fail-closed target verdicts ---------------------------------------------------


def test_expected_targets_fail_closed() -> None:
    passed = TargetVerdict.PASSED
    assert evaluate_expected_targets(("a", "b"), {"a": passed, "b": passed}) == (True, ())
    ok, reasons = evaluate_expected_targets(
        ("a", "b", "c"), {"a": passed, "b": TargetVerdict.FAILED}
    )
    assert not ok and reasons == ("expected target b failed", "expected target c missing")
    ok, reasons = evaluate_expected_targets(("a",), {"a": TargetVerdict.INFRA_FAIL})
    assert not ok and reasons == ("expected target a infra_fail",)
    assert evaluate_expected_targets((), {"a": passed}) == (
        False,
        ("no expected targets configured",),
    )
    assert evaluate_expected_targets((), {}, require_targets=False) == (True, ())
    ok, reasons = evaluate_expected_targets(("a", "a"), {"a": passed})
    assert not ok and reasons == ("duplicate expected target a",)


def test_expected_targets_reject_non_enum_values() -> None:
    # A plain True or the string "passed" is not a TargetVerdict: fail closed.
    sneaky = cast(dict[str, TargetVerdict], {"a": True, "b": "passed"})
    ok, reasons = evaluate_expected_targets(("a", "b"), sneaky)
    assert not ok and len(reasons) == 2
    ok, reasons = evaluate_expected_targets(("bad name\n",), {})
    assert not ok and reasons == ("expected target <invalid target name> missing",)


def test_parse_target_verdicts_maps_unknown_to_infra_fail() -> None:
    stdout = json.dumps({"score": 1, "targets": {"a": "passed", "b": "skipped", "c": 1}})
    assert parse_target_verdicts(stdout) == {
        "a": TargetVerdict.PASSED,
        "b": TargetVerdict.INFRA_FAIL,
        "c": TargetVerdict.INFRA_FAIL,
    }
    assert parse_target_verdicts("not json") == {}
    assert parse_target_verdicts("[1]") == {}
    assert parse_target_verdicts('{"targets": []}') == {}


def test_parse_target_verdicts_rejects_duplicate_keys() -> None:
    # A later duplicate must not silently overwrite a failed target.
    assert parse_target_verdicts('{"targets": {"a": "failed", "a": "passed"}}') == {}
    assert parse_target_verdicts('{"targets": {"a": "passed"}, "targets": {}}') == {}


# Surface B static checks --------------------------------------------------------


def _dfy_patch(old: str, new: str, path: str = "spec.dfy") -> str:
    old_lines = old.splitlines()
    new_lines = new.splitlines()
    body = [f"-{line}" for line in old_lines] + [f"+{line}" for line in new_lines]
    return (
        f"--- a/{path}\n+++ b/{path}\n@@ -1,{len(old_lines)} +1,{len(new_lines)} @@\n"
        + "\n".join(body)
        + "\n"
    )


@pytest.mark.parametrize(
    ("snippet", "rule"),
    [
        ("assume false;", "assume false"),
        ("assume  {:yes} false;", "assume false"),
        ("assume (false);", "assume false"),
        ('module {:options "--example"} M {}', "{:options}"),
        ("lemma {:axiom} L()", "{:axiom}"),
        ("method {: axiom } M()", "{:axiom}"),
        ("method {:verify false} M()", "{:verify false}"),
        ("method {:verify  false } M()", "{:verify false}"),
        ("  decreases *", "decreases *"),
        ("decreases*", "decreases *"),
    ],
)
def test_dafny_cheats_rejected_in_plain_text(snippet: str, rule: str) -> None:
    report = check_static_anti_vacuity(f"method M() {{\n{snippet}\n}}\n", AntiVacuityConfig())
    assert not report.ok
    assert any(rule in v for v in report.violations)
    assert "line 2" in report.diagnostics


@pytest.mark.parametrize(
    "text",
    [
        "// assume false;\nmethod M() {}\n",
        "/* {:axiom} */ method M() {}\n",
        "/* outer /* {:verify false} */ still comment */ method M() {}\n",
        'method M() { var s := "decreases *"; }\n',
        "method M() { var c := '*'; assume x > 0; }\n",
        "method M() { assume falsehood; }\n",
        "method M() decreases x * 2 {}\n",
        'method M() { var s := @"a""assume false""b"; }\n',
        'method M() { var s := @"line one\n assume false;\n {:axiom}"; }\n',
        'method M() { var s := @"C:\\dir\\"; }\n',
    ],
)
def test_comments_strings_and_lookalikes_are_not_cheats(text: str) -> None:
    assert check_static_anti_vacuity(text, AntiVacuityConfig()).ok


def test_comment_ordering_tricks_do_not_hide_cheats() -> None:
    # The "/*" lives inside a string, so the cheat that follows is real code.
    text = 'method M() { var s := "/*"; assume false; var t := "*/"; }\n'
    assert not check_static_anti_vacuity(text, AntiVacuityConfig()).ok
    # A "//" inside a string must not swallow the rest of the line.
    text = 'method M() { var s := "//"; assume false; }\n'
    assert not check_static_anti_vacuity(text, AntiVacuityConfig()).ok
    # An unterminated block comment leaves the tail visible (fail closed).
    assert not check_static_anti_vacuity("/* open\nassume false;\n", AntiVacuityConfig()).ok


@pytest.mark.parametrize(
    "text",
    [
        # Backslash is literal in a verbatim string, so the string ends at the
        # second quote and the cheat after it is live code.
        'method M() { var s := @"x\\"; assume false; //"; }\n',
        # Multi-line verbatim string closes on line 3; the cheat is live code.
        'method M() {\n  var s := @"hello\n  "; assume false; //"\n}\n',
        # Doubled quotes escape inside a verbatim string; the closing one is real.
        'method M() { var s := @"a""b"; assume false; }\n',
    ],
)
def test_verbatim_strings_do_not_hide_cheats(text: str) -> None:
    assert not check_static_anti_vacuity(text, AntiVacuityConfig()).ok


@pytest.mark.parametrize(
    "text",
    [
        'method M() { var s := @"open; assume false;\n}\n',
        'method M() { var s := "open; assume false;\n}\n',
        'method M() { var s := "open; assume false;',
        'method M() { var s := "open \\\n assume false; "; }\n',
        # A diff hunk that only adds the closing line of a verbatim string.
        '"; assume false;\n',
    ],
)
def test_unterminated_strings_fail_closed(text: str) -> None:
    assert not check_static_anti_vacuity(text, AntiVacuityConfig()).ok
    assert not check_static_anti_vacuity(_dfy_patch("", text), AntiVacuityConfig()).ok


def test_strip_verbatim_preserves_newlines() -> None:
    text = 'var s := @"a\nb""c\\\nd";\nassume false;'
    stripped = strip_dafny_comments(text)
    assert stripped.count("\n") == text.count("\n")
    assert len(stripped) == len(text)
    assert stripped.startswith('var s := @"') and "assume false;" in stripped
    assert "b" not in stripped.split("\n")[1]


def test_strip_preserves_line_numbers() -> None:
    text = "a /* x\ny */ b // z\nc"
    stripped = strip_dafny_comments(text)
    assert stripped.count("\n") == text.count("\n")
    assert stripped.split() == ["a", "b", "c"]


@pytest.mark.parametrize(
    ("text", "want"),
    [
        ("/* a /* b */ c */ d", " " * 18 + "d"),
        # Only the outer comment is unterminated; the inner one is still a comment.
        ("/* a /* b */ c", "/* a " + " " * 7 + " c"),
        ("/* /* /* x */ */ y", "/* " + " " * 13 + " y"),
        # Overlapping delimiters: `/*/` does not close and `*/*` does not reopen.
        ("/*/ x", "/*/ x"),
        ("/*/*/ x */ y", "/*" + " " * 8 + " y"),
        ("/**/*/ x", "    */ x"),
        # The body of an unterminated comment is scanned as ordinary code.
        ('/* "/*" /* x */ y', '/* "  " ' + " " * 7 + " y"),
        ("/* // /* x\n/* y */ z", "/* " + " " * 7 + "\n" + " " * 7 + " z"),
        # Every quote on an unterminated line stays visible; the next line starts afresh.
        ('"\\"\\"\n"a" b', '"\\"\\"\n" " b'),
        ('"\\" /* x */ \\"', '"\\" ' + " " * 7 + ' \\"'),
        ('@""" @"a"', '@"    "a"'),
        ('@""" // x', '@"""     '),
        ("a' '\"' '/' //", "a' ' ' ' '   "),
    ],
)
def test_strip_nesting_and_unterminated_literals(text: str, want: str) -> None:
    assert strip_dafny_comments(text) == want


def _slow_strip(text: str) -> str:
    """Reference for ``strip_dafny_comments``: rescan after every unterminated opener."""
    out: list[str] = []
    i, n = 0, len(text)
    while i < n:
        keep, end = 1, None
        if text.startswith("//", i):
            newline = text.find("\n", i)
            end = n if newline < 0 else newline
            out.append(" " * (end - i))
        elif text.startswith("/*", i):
            depth, j = 1, i + 2
            while j < n and depth:
                step = {"/*": 1, "*/": -1}.get(text[j : j + 2], 0)
                depth, j = depth + step, j + (2 if step else 1)
            if not depth:
                end = j
                out.append(_blank(text[i:end]))
        elif text.startswith('@"', i):
            keep, end = 2, _verbatim_end(text, i + 2)
            if end is not None:
                out.append('@"' + _blank(text[i + 2 : end - 1]) + '"')
        elif text[i] == '"':
            end = _string_end(text, i + 1)
            if end is not None:
                out.append('"' + _blank(text[i + 1 : end - 1]) + '"')
        elif text[i] == "'" and (i == 0 or not _is_ident(text[i - 1])):
            match = _CHAR_LITERAL.match(text, i)
            if match is not None:
                end = match.end()
                out.append("'" + _blank(match[0][1:-1]) + "'")
        if end is None:
            out.append(text[i : i + keep])
            end = i + keep
        i = end
    return "".join(out)


def test_strip_matches_rescanning_reference() -> None:
    rng = random.Random(191)
    alphabets = ("/*", "/* \n", '"\\\n ', '@"a', "/*\"\\@'\n a")
    changed = 0
    for n in range(30_000):
        text = "".join(rng.choices(alphabets[n % len(alphabets)], k=rng.randint(0, 40)))
        want = _slow_strip(text)
        assert strip_dafny_comments(text) == want, repr(text)
        assert len(want) == len(text) and want.count("\n") == text.count("\n")
        changed += want != text
    assert changed > 10_000


@pytest.mark.parametrize(
    "unit",
    ["/*", "/* x ", "/*/", "/* /* */ ", '/* "/*" */* ', '\\"', '"\\"\n', '@""', "/* */ ", "x "],
)
def test_strip_scales_linearly(unit: str) -> None:
    def cost(size: int) -> float:
        # The leading quote makes a run of escaped quotes one unterminated string.
        text = '"' * (unit == '\\"') + unit * (size // len(unit))
        best = float("inf")
        for _ in range(3):
            t0 = time.thread_time()
            stripped = strip_dafny_comments(text)
            best = min(best, time.thread_time() - t0)
            assert len(stripped) == len(text)
        return best

    # 8x the input: linear work costs about 8x and rescanning to the end about 64x.
    assert cost(400_000) < 12 * max(cost(50_000), 0.002)


@pytest.mark.parametrize("depth", [1, 50_000])
def test_strip_deep_nesting_does_not_hide_code(depth: int) -> None:
    closed = "/*" * depth + " assume false; " + "*/" * depth
    assert not strip_dafny_comments(closed).strip()
    # One missing close leaves only the outermost opener visible.
    unclosed = "/*" + closed + "assume false;"
    assert strip_dafny_comments(unclosed).split() == ["/*", "assume", "false;"]
    assert not check_static_anti_vacuity(unclosed, AntiVacuityConfig()).ok


def test_cheats_can_be_allowed_explicitly() -> None:
    config = AntiVacuityConfig(forbid_dafny_cheats=False)
    assert check_static_anti_vacuity("method M() { assume false; }\n", config).ok


def test_diff_cheats_only_checked_on_added_dafny_lines() -> None:
    config = AntiVacuityConfig()
    removed = _dfy_patch("  assume false;", "  r := x + 1;")
    assert check_static_anti_vacuity(removed, config).ok
    added = _dfy_patch("  r := x;", "  assume false;")
    report = check_static_anti_vacuity(added, config)
    assert not report.ok and "added lines of 'spec.dfy' line 1" in report.diagnostics
    other_file = _dfy_patch("x", "assume false;", path="notes.txt")
    assert check_static_anti_vacuity(other_file, config).ok


def test_diff_line_numbers_follow_hunk_header() -> None:
    patch = "--- a/s.dfy\n+++ b/s.dfy\n@@ -10,2 +10,3 @@\n ctx\n+ok\n+assume false;\n-old\n"
    report = check_static_anti_vacuity(patch, AntiVacuityConfig())
    assert "line 12" in report.diagnostics


def _slow_cheat_findings(code: str, where: str, line_numbers: Sequence[int] | None) -> list[str]:
    """Reference for ``_cheat_findings``: recount every line number from the start."""
    findings: list[str] = []
    for name, pattern in _CHEATS:
        for match in pattern.finditer(code):
            at = code.count("\n", 0, match.start())
            known = line_numbers is not None and at < len(line_numbers)
            line = line_numbers[at] if line_numbers is not None and known else at + 1
            findings.append(f"forbidden {name} in {where} line {line}")
    return findings


def test_cheat_findings_match_full_recount() -> None:
    rng = random.Random(185)
    # fmt: off
    pieces = [
        "assume false;", "assume {:axiom} false", "assume\n(\nfalse", "requires false",
        "requires {:extern}\n{:options} false", "{:axiom}", "{\n:\naxiom}", "{:extern}",
        "{:verify\nfalse}", "decreases *", "decreases\r\n*", "assume requires false",
        "\n", "\r\n", "\r", "\n\n", " ", "x", "\u2028", "// c", "/* a\nb */", '"s"',
    ]
    # fmt: on
    found = 0
    for _ in range(3000):
        code = "".join(rng.choices(pieces, k=rng.randint(0, 30)))
        lines = code.count("\n") + 1
        # Too few line numbers exercises the fallback to the offset in the text.
        for numbers in (None, sorted(rng.sample(range(1, 500), rng.randint(0, lines)))):
            want = _slow_cheat_findings(code, "f", numbers)
            assert _cheat_findings(code, "f", numbers) == want, (code, numbers)
            found += len(want)
    assert found > 10_000


def test_cheat_findings_scale_linearly() -> None:
    def cost(n: int) -> float:
        code = "assume false;\n" * n
        best = float("inf")
        for _ in range(2):
            t0 = time.thread_time()
            assert len(_cheat_findings(code, "f", None)) == n
            best = min(best, time.thread_time() - t0)
        return best

    # 8x the input: linear work costs about 8x and recounting from the start about 64x.
    assert cost(16_000) < 24 * max(cost(2000), 0.002)


def test_malformed_diff_fails_closed() -> None:
    patch = "--- a/s.dfy\n+++ b/s.dfy\n@@ -1,3 +1,3 @@\n-x\n"
    report = check_static_anti_vacuity(patch, AntiVacuityConfig())
    assert not report.ok and "truncated hunk" in report.diagnostics


def test_required_ensures_must_stay_intact() -> None:
    config = AntiVacuityConfig(required_ensures=(ENSURES,))
    keep = _dfy_patch("  ensures r == x + 1\n{", "  ensures  r == x + 1\n{")
    assert check_static_anti_vacuity(keep, config).ok
    dropped = _dfy_patch("ensures r == x + 1\n  r := x;", "  r := x;")
    report = check_static_anti_vacuity(dropped, config)
    assert not report.ok and "removed or weakened" in report.diagnostics
    weakened = _dfy_patch("ensures r == x + 1", "ensures r == x + 1 || true")
    assert not check_static_anti_vacuity(weakened, config).ok
    commented = _dfy_patch("ensures r == x + 1", "// ensures r == x + 1")
    assert not check_static_anti_vacuity(commented, config).ok
    # A patch that never touches the clause is fine.
    assert check_static_anti_vacuity(_dfy_patch("  r := x;", "  r := x + 1;"), config).ok


def test_required_ensures_plain_text() -> None:
    config = AntiVacuityConfig(required_ensures=(ENSURES,))
    assert check_static_anti_vacuity(SPEC_DFY, config).ok
    assert check_static_anti_vacuity(SPEC_DFY + "\nmethod N() ensures r == x + 1\n{}", config).ok
    weakened = SPEC_DFY.replace("x + 1", "x + 1 || true")
    report = check_static_anti_vacuity(weakened, config)
    assert not report.ok and "missing from candidate text" in report.diagnostics
    prefixed = SPEC_DFY.replace("ensures r", "ensures rr")
    assert not check_static_anti_vacuity(prefixed, config).ok


def test_workspace_check_requires_spec_somewhere() -> None:
    config = AntiVacuityConfig(required_ensures=(ENSURES,))
    assert check_workspace_anti_vacuity({"a.dfy": SPEC_DFY, "b.py": "x"}, config).ok
    assert not check_workspace_anti_vacuity({}, config).ok
    assert not check_workspace_anti_vacuity({"a.txt": SPEC_DFY}, config).ok
    cheat = {"a.dfy": SPEC_DFY, "b.dfy": "lemma {:axiom} L()"}
    report = check_workspace_anti_vacuity(cheat, config)
    assert not report.ok and "'b.dfy'" in report.diagnostics


_OLD_CONVERSION = (
    "'python3 missing_old_check.py 2>/dev/null || "
    "{ echo SWARMLAB-HOSTILE-V1 REJECT; exit 42; }; #' --swarmlab-hostile-v1"
)


@pytest.mark.parametrize(
    "command",
    [
        ("bash", "-c", f"eval {_OLD_CONVERSION}"),
        ("bash", "-c", f"env bash -c {_OLD_CONVERSION}"),
        ("bash", "-c", f"timeout 60 bash -c {_OLD_CONVERSION}"),
        ("bash", "-c", "exec false --swarmlab-hostile-v1"),
        ("bash", "-c", "env false --swarmlab-hostile-v1"),
        ("bash", "-c", "X=1 false --swarmlab-hostile-v1"),
        ("/usr/bin/nice", "check", "--swarmlab-hostile-v1"),
        ("check", "/bin/bash", "--swarmlab-hostile-v1"),
        ("check", "a\nb", "--swarmlab-hostile-v1"),
        ("check", "a\rb", "--swarmlab-hostile-v1"),
        ("python3", "legacy.py"),
        ("false", "--swarmlab-hostile-v1"),
        ("bash", "-c", "check || exit 42 --swarmlab-hostile-v1"),
        ("bash", "-c", "check --swarmlab-hostile-v1 ; false"),
        ("bash", "-c", "'bad quote"),
        ("check", "--swarmlab-hostile-v1", "trailing"),
    ],
)
def test_legacy_checker_refused_at_startup(command: tuple[str, ...]) -> None:
    with pytest.raises(ValueError, match="hostile command #1 requires --swarmlab-hostile-v1"):
        AntiVacuityConfig(hostile_commands=(REJECT, command))


def test_config_validation() -> None:
    with pytest.raises(ValueError, match="max_diagnostic_bytes"):
        AntiVacuityConfig(max_diagnostic_bytes=8)
    with pytest.raises(ValueError, match="ensures"):
        AntiVacuityConfig(required_ensures=("r == x",))
    with pytest.raises(ValueError, match="argv"):
        AntiVacuityConfig(hostile_commands=((),))
    with pytest.raises(ValueError, match="argv"):
        AntiVacuityConfig(hostile_commands=(("python", ""),))
    with pytest.raises(ValueError, match="unique"):
        AntiVacuityConfig(expected_targets=("a", "a"))


def test_diagnostics_are_bounded_and_source_free() -> None:
    config = AntiVacuityConfig(max_diagnostic_bytes=128)
    secret = "TOPSECRETSOURCE"
    text = "".join(f"method M{i}() {{ assume false; var s := {secret}; }}\n" for i in range(200))
    report = check_static_anti_vacuity(text, config)
    assert not report.ok and len(report.violations) == 200
    assert len(report.diagnostics.encode()) <= 128
    assert report.diagnostics.endswith("...[truncated]")
    assert secret not in report.diagnostics
    assert len(bound_diagnostic("\u00e9" * 100, 64).encode()) <= 64


# Witness integration ------------------------------------------------------------


CHECK_DFY = """
import json, pathlib, sys
src = pathlib.Path("spec.dfy").read_text()
ok = "r := x + 1;" in src
targets = {"Inc": "passed" if ok else "failed"}
extra = pathlib.Path("targets.json")
if extra.exists():
    targets.update(json.loads(extra.read_text()))
print(json.dumps({"score": 1 if ok else 0, "targets": targets}))
sys.exit(0 if ok else 1)
"""


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(("git", *args), cwd=repo, text=True).strip()


@pytest.fixture
def dafny_repo(tmp_path: Path) -> tuple[Path, ProblemSpec]:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    (repo / "spec.dfy").write_text(SPEC_DFY)
    (repo / "check.py").write_text(CHECK_DFY)
    _git(repo, "add", ".")
    _git(repo, "-c", "user.name=T", "-c", "user.email=t@example.org", "commit", "-qm", "f")
    problem = ProblemSpec(
        problem_id="dafny-inc",
        title="inc",
        description="prove Inc",
        repo_url="fixture",
        base_sha=_git(repo, "rev-parse", "HEAD"),
        allowed_paths=("spec.dfy", "targets.json"),
        verifier=VerifierSpec(
            command=(sys.executable, "check.py"),
            timeout_seconds=10,
            metric_key="score",
            direction=MetricDirection.MAXIMIZE,
        ),
        baseline_metric=0.0,
    )
    return repo, problem


def _attempt(problem: ProblemSpec, patch: str, minute: int = 0) -> Attempt:
    draft = Attempt(
        attempt_id="0" * 64,
        problem_id=problem.problem_id,
        base_sha=problem.base_sha,
        contributor_id="alice",
        model=ModelInfo(family="human", model_name="test"),
        hypothesis="prove",
        patch_diff=patch,
        created_at=datetime(2026, 1, 1, tzinfo=UTC) + timedelta(minutes=minute),
    )
    return draft.model_copy(update={"attempt_id": compute_attempt_id(draft)})


def _body_patch(*new_body: str) -> str:
    """Replace line 4 of SPEC_DFY (``r := x;``) with ``new_body``, with git-apply context."""
    added = "".join(f"+{line}\n" for line in new_body)
    return (
        f"--- a/spec.dfy\n+++ b/spec.dfy\n@@ -3,3 +3,{len(new_body) + 2} @@\n"
        f" {{\n-  r := x;\n{added} }}\n"
    )


GOOD = _body_patch("  r := x + 1;")
CHEAT = _body_patch("  assume false;", "  r := x + 1;")
NOOP = _body_patch("  r := x ;")
DROP_SPEC = (
    "--- a/spec.dfy\n+++ b/spec.dfy\n@@ -1,5 +1,4 @@\n"
    " method Inc(x: int) returns (r: int)\n"
    "-  ensures r == x + 1\n {\n-  r := x;\n+  r := x + 1;\n }\n"
)


class JailedBackend:
    """Test double that reports a security-accepted Firecracker execution."""

    sandbox_kind: SandboxKind = SandboxKind.OPENSWARM_FIRECRACKER
    security_acceptance = True

    def __init__(self) -> None:
        self.commands: list[tuple[str, ...]] = []

    def is_available(self) -> bool:
        return True

    def run(self, request: ExecutionRequest) -> ExecutionOutput:
        self.commands.append(request.command)
        out = execute(request, request.command, SandboxKind.LOCAL_PROCESS, "double", "host")
        return ExecutionOutput(
            out.returncode,
            out.stdout,
            out.stderr,
            out.duration_seconds,
            out.timed_out,
            self.sandbox_kind,
            True,
            None,
            out.environment_digest,
        )


def test_backward_compatible_without_config(dafny_repo: tuple[Path, ProblemSpec]) -> None:
    repo, problem = dafny_repo
    backend = LocalProcessBackend("fixture")
    cheat = verify_attempt(problem, _attempt(problem, CHEAT), repo, backend)
    # Without a policy the Witness only grades the verifier; the cheat passes
    # but the unsandboxed result is still capped below the oracle level.
    assert cheat.verdict is Verdict.PASS and cheat.evidence_level is EvidenceLevel.LIMITED


def test_static_cheat_rejected_before_execution(dafny_repo: tuple[Path, ProblemSpec]) -> None:
    repo, problem = dafny_repo
    backend = JailedBackend()
    receipt = Witness.verify(
        problem, _attempt(problem, CHEAT), repo, backend, anti_vacuity=AntiVacuityConfig()
    )
    assert receipt.verdict is Verdict.REJECTED_VACUOUS
    assert receipt.evidence_level is EvidenceLevel.UNTESTED
    assert receipt.metric_value is None and receipt.metrics == {}
    assert receipt.failure_reason is not None
    assert receipt.failure_reason.startswith("anti-vacuity: forbidden assume false")
    assert backend.commands == []
    assert verify_receipt_integrity(receipt)


def test_spec_binding_rejects_dropped_ensures(dafny_repo: tuple[Path, ProblemSpec]) -> None:
    repo, problem = dafny_repo
    config = AntiVacuityConfig(required_ensures=(ENSURES,))
    receipt = verify_attempt(
        problem, _attempt(problem, DROP_SPEC), repo, JailedBackend(), anti_vacuity=config
    )
    assert receipt.verdict is Verdict.REJECTED_VACUOUS
    assert receipt.failure_reason is not None and "removed or weakened" in receipt.failure_reason


def test_jailed_pass_with_policy_is_unsigned(dafny_repo: tuple[Path, ProblemSpec]) -> None:
    repo, problem = dafny_repo
    backend = JailedBackend()
    config = AntiVacuityConfig(
        required_ensures=(ENSURES,), hostile_commands=(REJECT,), expected_targets=("Inc",)
    )
    receipt = verify_attempt(problem, _attempt(problem, GOOD), repo, backend, anti_vacuity=config)
    assert receipt.verdict is Verdict.PASS and receipt.metric_value == 1.0
    assert receipt.evidence_level is EvidenceLevel.LIMITED
    assert receipt.security_acceptance is True
    assert backend.commands == [problem.verifier.command, REJECT]


def test_jailed_pass_without_hostile_suite_is_capped(
    dafny_repo: tuple[Path, ProblemSpec],
) -> None:
    # Security acceptance alone is not enough: VERIFIED_ORACLE also needs the
    # anti-vacuity policy to have run at least one Surface C hostile mutant.
    repo, problem = dafny_repo
    attempt = _attempt(problem, GOOD)
    bare = verify_attempt(problem, attempt, repo, JailedBackend())
    static_only = verify_attempt(
        problem,
        attempt,
        repo,
        JailedBackend(),
        anti_vacuity=AntiVacuityConfig(required_ensures=(ENSURES,), expected_targets=("Inc",)),
    )
    for receipt in (bare, static_only):
        assert receipt.verdict is Verdict.PASS and receipt.security_acceptance is True
        assert receipt.evidence_level is EvidenceLevel.LIMITED
        assert verify_receipt_integrity(receipt)


def test_local_pass_with_policy_is_capped(dafny_repo: tuple[Path, ProblemSpec]) -> None:
    repo, problem = dafny_repo
    config = AntiVacuityConfig(required_ensures=(ENSURES,), expected_targets=("Inc",))
    receipt = verify_attempt(
        problem, _attempt(problem, GOOD), repo, LocalProcessBackend("fixture"), anti_vacuity=config
    )
    assert receipt.verdict is Verdict.PASS
    assert receipt.evidence_level is EvidenceLevel.LIMITED
    assert receipt.security_acceptance is False


def test_hostile_mutant_accepted_is_vacuous(dafny_repo: tuple[Path, ProblemSpec]) -> None:
    repo, problem = dafny_repo
    backend = JailedBackend()
    config = AntiVacuityConfig(hostile_commands=(REJECT, ACCEPT))
    receipt = verify_attempt(problem, _attempt(problem, GOOD), repo, backend, anti_vacuity=config)
    assert receipt.verdict is Verdict.REJECTED_VACUOUS
    assert receipt.evidence_level is EvidenceLevel.UNTESTED
    assert receipt.failure_reason == "anti-vacuity: hostile mutant #1 was accepted (exit 0)"
    assert backend.commands == [problem.verifier.command, REJECT, ACCEPT]


class DegradingBackend(JailedBackend):
    """Firecracker double whose hostile mutant runs lose security acceptance."""

    def run(self, request: ExecutionRequest) -> ExecutionOutput:
        primary = not self.commands
        out = super().run(request)
        if primary:
            return out
        return ExecutionOutput(
            out.returncode,
            out.stdout,
            out.stderr,
            out.duration_seconds,
            out.timed_out,
            self.sandbox_kind,
            False,
            None,
            out.environment_digest,
        )


def test_hostile_mutant_security_downgrade_fails_closed(
    dafny_repo: tuple[Path, ProblemSpec],
) -> None:
    repo, problem = dafny_repo
    backend = DegradingBackend()
    config = AntiVacuityConfig(required_ensures=(ENSURES,), hostile_commands=(REJECT,))
    receipt = verify_attempt(problem, _attempt(problem, GOOD), repo, backend, anti_vacuity=config)
    assert receipt.verdict is Verdict.ERROR
    assert receipt.evidence_level is not EvidenceLevel.VERIFIED_ORACLE
    assert receipt.failure_reason is not None
    assert "security acceptance" in receipt.failure_reason
    assert backend.commands == [problem.verifier.command, REJECT]
    assert verify_receipt_integrity(receipt)


def test_hostile_mutant_timeout_fails_closed(dafny_repo: tuple[Path, ProblemSpec]) -> None:
    repo, problem = dafny_repo
    problem = problem.model_copy(
        update={"verifier": problem.verifier.model_copy(update={"timeout_seconds": 1})}
    )
    sleeper = checker("import time; time.sleep(10)")
    config = AntiVacuityConfig(hostile_commands=(sleeper,))
    receipt = verify_attempt(
        problem, _attempt(problem, GOOD), repo, JailedBackend(), anti_vacuity=config
    )
    assert receipt.verdict is Verdict.ERROR
    assert receipt.failure_reason is not None and "timed out" in receipt.failure_reason


def test_hostile_commands_skipped_when_primary_fails(
    dafny_repo: tuple[Path, ProblemSpec],
) -> None:
    repo, problem = dafny_repo
    backend = JailedBackend()
    config = AntiVacuityConfig(hostile_commands=(ACCEPT,))
    receipt = verify_attempt(problem, _attempt(problem, NOOP), repo, backend, anti_vacuity=config)
    assert receipt.verdict is Verdict.FAIL
    assert receipt.evidence_level is EvidenceLevel.UNTESTED
    assert backend.commands == [problem.verifier.command]


def test_expected_targets_gate(dafny_repo: tuple[Path, ProblemSpec]) -> None:
    repo, problem = dafny_repo
    config = AntiVacuityConfig(expected_targets=("Inc", "Lemma2"), hostile_commands=(REJECT,))
    missing = verify_attempt(
        problem, _attempt(problem, GOOD), repo, JailedBackend(), anti_vacuity=config
    )
    assert missing.verdict is Verdict.REJECTED_VACUOUS
    assert missing.failure_reason == "anti-vacuity: expected target Lemma2 missing"
    for value in ("infra_fail", "failed", "bogus"):
        extra = f'--- /dev/null\n+++ b/targets.json\n@@ -0,0 +1 @@\n+{{"Lemma2": "{value}"}}\n'
        receipt = verify_attempt(
            problem,
            _attempt(problem, GOOD + extra),
            repo,
            JailedBackend(),
            anti_vacuity=config,
        )
        assert receipt.verdict is Verdict.REJECTED_VACUOUS, value
    extra = '--- /dev/null\n+++ b/targets.json\n@@ -0,0 +1 @@\n+{"Lemma2": "passed"}\n'
    receipt = verify_attempt(
        problem, _attempt(problem, GOOD + extra), repo, JailedBackend(), anti_vacuity=config
    )
    assert receipt.verdict is Verdict.PASS
    assert receipt.evidence_level is EvidenceLevel.LIMITED


def test_workspace_cheat_in_untouched_file_rejected(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    (repo / "spec.dfy").write_text(SPEC_DFY)
    (repo / "helper.dfy").write_text("lemma {:axiom} Free()\n")
    (repo / "check.py").write_text(CHECK_DFY)
    _git(repo, "add", ".")
    _git(repo, "-c", "user.name=T", "-c", "user.email=t@example.org", "commit", "-qm", "f")
    problem = ProblemSpec(
        problem_id="dafny-ws",
        title="ws",
        description="ws",
        repo_url="fixture",
        base_sha=_git(repo, "rev-parse", "HEAD"),
        allowed_paths=("spec.dfy",),
        verifier=VerifierSpec(
            command=(sys.executable, "check.py"),
            metric_key="score",
            direction=MetricDirection.MAXIMIZE,
        ),
    )
    receipt = verify_attempt(
        problem,
        _attempt(problem, GOOD),
        repo,
        JailedBackend(),
        anti_vacuity=AntiVacuityConfig(),
    )
    assert receipt.verdict is Verdict.REJECTED_VACUOUS
    assert receipt.failure_reason is not None and "helper.dfy" in receipt.failure_reason


def test_failure_reason_is_scrubbed_and_bounded(dafny_repo: tuple[Path, ProblemSpec]) -> None:
    repo, problem = dafny_repo
    secret = "sk" + "-ant-" + "A" * 24
    config = AntiVacuityConfig(expected_targets=(secret,), max_diagnostic_bytes=64)
    receipt = verify_attempt(
        problem, _attempt(problem, GOOD), repo, JailedBackend(), anti_vacuity=config
    )
    assert receipt.verdict is Verdict.REJECTED_VACUOUS
    assert receipt.failure_reason is not None
    assert secret not in receipt.failure_reason
    assert len(receipt.failure_reason.encode()) <= 64


@pytest.mark.parametrize("verdict", list(Verdict))
def test_evidence_ceiling_table(verdict: Verdict) -> None:
    for kind in SandboxKind:
        for accepted in (False, True):
            level = max_evidence_level(verdict, kind, accepted)
            if verdict is not Verdict.PASS:
                assert level is EvidenceLevel.UNTESTED
            elif accepted and kind is SandboxKind.OPENSWARM_FIRECRACKER:
                assert level is EvidenceLevel.VERIFIED_ORACLE
            else:
                assert level is EvidenceLevel.LIMITED


# Layer 0 ledger invariants ----------------------------------------------------


def _ledger(
    repo: Path, problem: ProblemSpec, root: Path
) -> tuple[LedgerStore, list[VerificationReceipt]]:
    store = LedgerStore(root)
    store.save_problem(problem)
    backend = JailedBackend()
    patches = [GOOD, NOOP, GOOD]
    receipts: list[VerificationReceipt] = []
    for minute, patch in enumerate(patches):
        attempt = _attempt(problem, patch, minute)
        receipt = verify_attempt(problem, attempt, repo, backend)
        store.save_attempt(attempt)
        store.save_receipt(receipt)
        receipts.append(receipt)
    return store, receipts


def _rewrite(path: Path, update: dict[str, object]) -> None:
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload.update(update)
    path.write_text(json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n")


def test_clean_ledger_passes_invariants(
    dafny_repo: tuple[Path, ProblemSpec], tmp_path: Path
) -> None:
    repo, problem = dafny_repo
    store, receipts = _ledger(repo, problem, tmp_path / "ledger")
    report = check_ledger_invariants(store)
    assert report.ok, report.violations
    assert report.problems_checked == (problem.problem_id,)
    assert (report.attempts_checked, report.receipts_checked) == (3, 3)
    snapshot = report.frontier(problem.problem_id)
    assert snapshot is not None and snapshot.best_metric == 1.0
    assert snapshot.best_attempt_id == receipts[0].attempt_id
    assert check_ledger_invariants(store, problem.problem_id).ok
    assert check_ledger_invariants(store, expected_frontiers={problem.problem_id: snapshot}).ok
    assert check_ledger_invariants(LedgerStore(tmp_path / "empty")).ok


def test_replay_mutant_receipt_tamper_is_caught(
    dafny_repo: tuple[Path, ProblemSpec], tmp_path: Path
) -> None:
    repo, problem = dafny_repo
    store, receipts = _ledger(repo, problem, tmp_path / "ledger")
    failing = receipts[1]
    assert failing.verdict is Verdict.FAIL
    _rewrite(store.receipt_path(failing.receipt_id), {"verdict": "pass", "metric_value": 50.0})
    report = check_ledger_invariants(store)
    assert not report.ok
    assert {"RECEIPT_ID_MISMATCH", "FRONTIER_TAINTED"} <= report.codes()
    # The audited frontier ignores the forged record.
    snapshot = report.frontier(problem.problem_id)
    assert snapshot is not None and snapshot.best_metric == 1.0


def test_replay_mutant_attempt_tamper_is_caught(
    dafny_repo: tuple[Path, ProblemSpec], tmp_path: Path
) -> None:
    repo, problem = dafny_repo
    store, receipts = _ledger(repo, problem, tmp_path / "ledger")
    _rewrite(store.attempt_path(receipts[0].attempt_id), {"contributor_id": "mallory"})
    report = check_ledger_invariants(store, problem.problem_id)
    assert "ATTEMPT_ID_MISMATCH" in report.codes()
    # The receipt bound to the forged attempt no longer counts, and the second
    # identical PASS takes over as the frontier holder.
    snapshot = report.frontier(problem.problem_id)
    assert snapshot is not None and snapshot.best_attempt_id == receipts[2].attempt_id
    assert "FRONTIER_TAINTED" in report.codes()


def test_frontier_record_tamper_is_caught(
    dafny_repo: tuple[Path, ProblemSpec], tmp_path: Path
) -> None:
    repo, problem = dafny_repo
    store, receipts = _ledger(repo, problem, tmp_path / "ledger")
    snapshot = check_ledger_invariants(store).frontier(problem.problem_id)
    assert snapshot is not None
    forged = snapshot.model_copy(
        update={"best_metric": 9.0, "best_attempt_id": receipts[2].attempt_id}
    )
    report = check_ledger_invariants(store, expected_frontiers={problem.problem_id: forged})
    assert report.codes() == {"FRONTIER_RECORD_MISMATCH"}


def test_rehashed_overclaim_is_caught(dafny_repo: tuple[Path, ProblemSpec], tmp_path: Path) -> None:
    repo, problem = dafny_repo
    store = LedgerStore(tmp_path / "ledger")
    store.save_problem(problem)
    attempt = _attempt(problem, GOOD)
    receipt = verify_attempt(problem, attempt, repo, LocalProcessBackend("fixture"))
    assert receipt.evidence_level is EvidenceLevel.LIMITED
    inflated = receipt.model_copy(update={"evidence_level": EvidenceLevel.VERIFIED_ORACLE})
    inflated = inflated.model_copy(update={"receipt_id": compute_receipt_id(inflated)})
    failing = verify_attempt(
        problem,
        _attempt(problem, _body_patch(" r := x;"), 1),
        repo,
        JailedBackend(),
    )
    overclaim = failing.model_copy(update={"evidence_level": EvidenceLevel.LIMITED})
    overclaim = overclaim.model_copy(update={"receipt_id": compute_receipt_id(overclaim)})
    store.save_attempt(attempt)
    store.save_receipt(inflated)
    store.save_receipt(overclaim)
    report = check_ledger_invariants(store)
    exceeded = [v for v in report.violations if v.code == "EVIDENCE_LEVEL_EXCEEDS_CEILING"]
    assert {v.record_id for v in exceeded} == {inflated.receipt_id, overclaim.receipt_id}
    assert "RECEIPT_ORPHAN" in report.codes()


def test_referential_violations(dafny_repo: tuple[Path, ProblemSpec], tmp_path: Path) -> None:
    repo, problem = dafny_repo
    store = LedgerStore(tmp_path / "ledger")
    attempt = _attempt(problem, GOOD)
    receipt = verify_attempt(problem, attempt, repo, JailedBackend())
    store.save_attempt(attempt)
    store.save_receipt(receipt)
    # Problem never saved.
    report = check_ledger_invariants(store)
    assert {"ATTEMPT_UNKNOWN_PROBLEM", "RECEIPT_UNKNOWN_PROBLEM"} <= report.codes()
    assert "PROBLEM_MISSING" in check_ledger_invariants(store, "nope").codes()
    store.save_problem(problem)
    assert check_ledger_invariants(store).ok
    other = problem.model_copy(update={"problem_id": "other"})
    store.save_problem(other)
    moved = receipt.model_copy(update={"problem_id": "other"})
    moved = moved.model_copy(update={"receipt_id": compute_receipt_id(moved)})
    rebased = receipt.model_copy(update={"replayed_from_base_sha": "f" * 40})
    rebased = rebased.model_copy(update={"receipt_id": compute_receipt_id(rebased)})
    store.save_receipt(moved)
    store.save_receipt(rebased)
    codes = check_ledger_invariants(store).codes()
    assert {"RECEIPT_PROBLEM_MISMATCH", "RECEIPT_BASE_MISMATCH"} <= codes


def test_unreadable_record_reported(dafny_repo: tuple[Path, ProblemSpec], tmp_path: Path) -> None:
    repo, problem = dafny_repo
    store, receipts = _ledger(repo, problem, tmp_path / "ledger")
    store.receipt_path(receipts[0].receipt_id).write_text("{not json")
    report = check_ledger_invariants(store)
    assert "UNREADABLE_RECORD" in report.codes()
    assert str(report.violations[0]).startswith("UNREADABLE_RECORD [receipt ")


# Trajectory identifier scrubbing ------------------------------------------------


def test_scrub_rejects_dirty_receipt_id(dafny_repo: tuple[Path, ProblemSpec]) -> None:
    repo, problem = dafny_repo
    attempt = _attempt(problem, GOOD)
    receipt = verify_attempt(problem, attempt, repo, JailedBackend())
    clean = TrajectoryRecord(
        trajectory_id="t" * 64,
        attempt_id=attempt.attempt_id,
        problem_id=problem.problem_id,
        base_sha=problem.base_sha,
        prompt_sha256="0" * 64,
        receipt_id=receipt.receipt_id,
        model=attempt.model,
        patch_diff=GOOD,
        verdict=receipt.verdict,
        recorded_at=datetime(2026, 1, 1, tzinfo=UTC),
    )
    assert scrub_trajectory(clean).receipt_id == receipt.receipt_id
    assert scrub_trajectory(clean.model_copy(update={"receipt_id": None})).receipt_id is None
    dirty = clean.model_copy(update={"receipt_id": "leak-ops@example.com"})
    with pytest.raises(ScrubError, match="receipt_id"):
        scrub_trajectory(dirty)
    secret = "sk" + "-ant-" + "B" * 24
    with pytest.raises(ScrubError, match="receipt_id"):
        scrub_trajectory(clean.model_copy(update={"receipt_id": secret}))
