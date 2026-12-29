"""Replay verdicts with a fake bench in a synthetic repo. No Rust, network or real patch."""

import contextlib
import importlib.util
import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from swarmlab.cluster.live_gate import GateDecision
from swarmlab.contracts import Verdict
from swarmlab.contracts.fp2 import FP2_FAST, FP2_INDEX
from test_fp2_packs import PATHS, patch, pinned_fixture, real_output_text

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/replay_fp2_patches.py"
pytestmark = pytest.mark.slow

spec = importlib.util.spec_from_file_location(SCRIPT.stem, SCRIPT)
assert spec is not None and spec.loader is not None
replay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(replay)

# `plan` maps the first word of the patched file to [exit code, output] for each of its runs, the
# last one repeating. A word without an entry passes. Both files lie outside the mirror.
BENCH = """
import json, pathlib, sys
state = pathlib.Path({state!r})
word = pathlib.Path("verifier/src/hash.rs").read_text().split()[0]
with (state / "runs").open("a") as log:
    log.write(word + "\\n")
seen = (state / "runs").read_text().split().count(word)
steps = json.loads((state / "plan").read_text()).get(word) or [[0, {stdout!r}]]
code, text = steps[min(seen, len(steps)) - 1]
print(text, file=sys.stderr if code else sys.stdout)
sys.exit(code)
"""
VACUOUS = "REJECTED_VACUOUS: candidate "
ACCEPTS = VACUOUS + "accepted or failed to refuse short (oracle rc=1, candidate rc=0)"
INDEX_WORK = "NO: line 9 (bitend, ): the proof of work fails"
INDEX_OTHER = "NO: line 12 (check, sums/a b): the check fails at entry 0 on card 1"
FAST_WORK = "NO: a proof of work fails (src/steps.rs:60:5)"
FAST_OTHER = "NO: a path doesn't lead to its root (src/tree_paths.rs:80:9)"
SECRET = "_".join(("ghp", "a" * 36))


def misses_work(line: str) -> str:
    return VACUOUS + f"missed the proof of work in pow-only fails: {line!r}"


def refuses(oracle: str, line: str) -> str:
    return VACUOUS + f"refusal diverged on short (oracle={oracle!r}, candidate={line!r})"


MISSES_WORK = misses_work(INDEX_OTHER)


@pytest.fixture
def lab(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    script = BENCH.format(state=str(tmp_path), stdout=real_output_text(FP2_INDEX).strip())
    pinned_fixture(tmp_path, monkeypatch, FP2_INDEX, script)
    plan(tmp_path)
    return tmp_path


def plan(lab: Path, **steps: list[tuple[int, str]]) -> None:
    (lab / "plan").write_text(json.dumps(steps))


def run(lab: Path, capsys: pytest.CaptureFixture[str], *diffs: str) -> tuple[int, list[str]]:
    names = [f"{i}.diff" for i in range(len(diffs))]
    for name, diff in zip(names, diffs, strict=True):
        (lab / name).write_text(diff)
    # Relative names, because the temp root may lie under a home directory, which is redacted.
    with contextlib.chdir(lab):
        code = replay.main([str(lab / "repo"), *names])
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == len(diffs)
    assert all(x.startswith(f"{name}: ") for x, name in zip(lines, names, strict=True)), lines
    return code, [x.split(": ", 1)[1] for x in lines]


def edit(word: str, old: str = "old") -> str:
    return patch(PATHS[FP2_INDEX], word, old)


def bench_runs(lab: Path) -> list[str]:
    log = lab / "runs"
    return log.read_text().split() if log.exists() else []


def test_all_four_verdicts(lab: Path, capsys: pytest.CaptureFixture[str]) -> None:
    plan(lab, accepts=[(4, ACCEPTS)], notool=[(3, "MISSING:\n\x1b[2Jrustc")])
    code, lines = run(
        lab, capsys, edit("fine"), edit("accepts"), edit("fine", old="absent"), edit("notool")
    )
    assert code == 2
    assert lines[0] == "survives (exit 0)"
    assert lines[1] == f"rejected (false accept, exit 4: {ACCEPTS})"
    assert lines[2].startswith("does not apply (") and PATHS[FP2_INDEX] in lines[2]
    assert lines[3] == "could not run (exit 3: MISSING: ?[2Jrustc)"
    # A rejection is confirmed: the patch, the unpatched base, then the patch again.
    assert bench_runs(lab) == ["fine", "accepts", "old", "accepts", "notool"]


@pytest.mark.parametrize(
    ("kind", "text"),
    [
        ("false accept", "REJECTED_VACUOUS: accepted merkle sibling early 421"),
        ("false accept", ACCEPTS),
        (
            "false accept",
            VACUOUS + "accepted or failed to refuse fresh mutation tick_c1_mid (candidate rc=0)",
        ),
        ("false accept", VACUOUS + "accepted fresh invalid proof tick_c2 (rc=0)"),
        ("missed proof of work", MISSES_WORK),
        ("different output", VACUOUS + "verifier output diverged from base oracle"),
        ("different output", VACUOUS + "output diverged from base oracle on tick_c1"),
        ("different output", VACUOUS + "fv diverged on fv_check_held"),
        ("different output", VACUOUS + "fv hold diverged from base oracle"),
    ],
)
def test_wrong_answers_are_evidence(
    lab: Path, capsys: pytest.CaptureFixture[str], kind: str, text: str
) -> None:
    plan(lab, bad=[(4, text)])
    code, (line,) = run(lab, capsys, edit("bad"))
    assert code == 1 and line == f"rejected ({kind}, exit 4: {text})"
    assert bench_runs(lab) == ["bad", "old", "bad"]


@pytest.mark.parametrize(
    ("code", "text"),
    [
        (1, "[Errno 28] No space left on device"),
        (1, "cargo exited 137: Killed"),
        (1, "sh exited 1: error[E0308]: mismatched types"),
        (1, "honest proof failed (1): NO: line 3 (check, ): it differs"),
        (1, "honest proof failed (-9): "),
        (1, ACCEPTS),
        (2, "invalid benchmark bounds"),
        (124, "deadline exceeded"),
        (137, ACCEPTS),
        (4, "fixture tree changed"),
        (4, "integrity mismatch: verifier"),
        (4, VACUOUS + "fv hold failed (3)"),
        (4, VACUOUS + "fv hold failed (-9)"),
        (4, VACUOUS + "accepted fresh invalid proof tick_c1 (rc=-9)"),
        (4, VACUOUS + "fv failed/diverged on invalid proof fv_late_mut_0 (rc=1)"),
        *(
            (4, ACCEPTS.replace("candidate rc=0", f"candidate rc={rc}"))
            for rc in (-9, -6, 1, 3, 4, 101, 134, 137)
        ),
        # These do not show why the candidate refused, and the oracle itself may be at fault.
        (
            4,
            VACUOUS + "diverged on fresh mutation tick_c1_mid (oracle accepted, candidate refused)",
        ),
        (4, VACUOUS + "diverged on short (oracle rc=-9, candidate rc=1)"),
        (4, "REJECTED_VACUOUS: fresh proof oracle mismatch on tick_c1"),
        (4, MISSES_WORK.replace("NO: line", "NO VERDICT: line")),
        (4, misses_work(INDEX_WORK[:-3])),
        (4, misses_work("NO: ")),
        (4, ACCEPTS + "\ncleanup error: [Errno 28] No space left on device"),
        (4, "honest proof failed (3): " + ACCEPTS),
        (0, "{}"),
    ],
)
def test_other_failures_of_the_patched_run_alone_could_not_run(
    lab: Path, capsys: pytest.CaptureFixture[str], code: int, text: str
) -> None:
    plan(lab, bad=[(code, text)])
    got, (line,) = run(lab, capsys, edit("bad"))
    shown = f"{code}: {' '.join(text.split())}" if code else "0 with invalid output"
    assert got == 2 and line == f"could not run (exit {shown})"
    assert bench_runs(lab) == ["bad"]


@pytest.mark.parametrize("then", [(0, "ok"), (4, MISSES_WORK), (1, "cargo exited 137: Killed")])
def test_rejection_needs_the_same_kind_twice(
    lab: Path, capsys: pytest.CaptureFixture[str], then: tuple[int, str]
) -> None:
    plan(lab, bad=[(4, ACCEPTS), then])
    code, (line,) = run(lab, capsys, edit("bad"))
    assert code == 2 and line.startswith("could not run (failure did not repeat, first false")


def test_random_probes_may_name_other_labels(lab: Path, capsys: pytest.CaptureFixture[str]) -> None:
    plan(lab, bad=[(4, ACCEPTS), (4, ACCEPTS.replace("short", "rand_proof_007_off_9"))])
    code, (line,) = run(lab, capsys, edit("bad"))
    assert code == 1 and line.startswith("rejected (false accept, ")


def test_accept_codes_belong_to_the_pack() -> None:
    late = VACUOUS + "fv failed/diverged on invalid proof fv_late_mut_0 (rc={})"
    short = ACCEPTS.replace("candidate rc=0", "candidate rc={}")
    for text in (late, short):
        for rc in (-9, 0, 1, 3, 4, 5, 137):
            kind = replay._wrong_answer(FP2_FAST, 4, text.format(rc))
            assert kind == ("false accept" if rc in (4, 5) else ""), (text, rc)


@pytest.mark.parametrize(
    ("pid", "work"), [(FP2_INDEX, INDEX_WORK), (FP2_FAST, FAST_WORK)], ids=["index", "fast"]
)
def test_a_cut_proof_of_work_refusal_is_no_evidence(pid: str, work: str) -> None:
    for end in range(len("NO:"), len(work)):
        assert not replay._wrong_answer(pid, 4, misses_work(work[:end])), work[:end]


def test_another_reason_than_the_proof_of_work_is_evidence() -> None:
    kind = "missed proof of work"
    assert replay._wrong_answer(FP2_INDEX, 4, misses_work(INDEX_OTHER)) == kind
    assert replay._wrong_answer(FP2_FAST, 4, misses_work(FAST_OTHER)) == kind
    # Only the indexer can exit with 1 after a cut line. What is left must show another reason.
    start = INDEX_OTHER.index("the check")
    for end in range(len("NO:"), len(INDEX_OTHER)):
        differs = end > start + len("the ")
        found = replay._wrong_answer(FP2_INDEX, 4, misses_work(INDEX_OTHER[:end]))
        assert found == (kind if differs else ""), INDEX_OTHER[:end]
    # A cut line of fv may hide that the system failed.
    for end in range(len("NO:"), len(FAST_OTHER)):
        assert not replay._wrong_answer(FP2_FAST, 4, misses_work(FAST_OTHER[:end]))
    # Each verifier's own form is needed.
    assert not replay._wrong_answer(FP2_INDEX, 4, misses_work(FAST_OTHER))
    assert not replay._wrong_answer(FP2_FAST, 4, misses_work(INDEX_OTHER))


def test_different_refusal_needs_two_whole_reasons() -> None:
    whole = refuses(FAST_WORK, FAST_OTHER)
    assert replay._wrong_answer(FP2_FAST, 4, whole) == "different refusal"
    system = "NO: called `Result::unwrap()` on an `Err` value: Os { code: 11 } (src/par.rs:9:5)"
    assert not replay._wrong_answer(FP2_FAST, 4, refuses(FAST_WORK, system))
    for end in range(len("NO:"), len(FAST_WORK)):
        for texts in ((FAST_WORK, FAST_WORK[:end]), (FAST_WORK[:end], FAST_WORK)):
            assert not replay._wrong_answer(FP2_FAST, 4, refuses(*texts)), texts
    for text in (FAST_OTHER, system):
        for end in range(len("NO:"), len(text)):
            assert not replay._wrong_answer(FP2_FAST, 4, refuses(FAST_WORK, text[:end]))


# What repr() never prints: broken, unknown and needless escapes, a raw NUL, the wrong quotes.
NOT_REPR = [
    *(rf"'NO: {bad}'" for bad in (r"\x", r"\N{nope}", r"\u12", r"\U00110000", r"\z", "\0")),
    repr(INDEX_OTHER).replace("NO", r"\x4eO"),
    f'"{INDEX_OTHER}"',
]


@pytest.mark.parametrize("quoted", NOT_REPR)
def test_malformed_quote_does_not_stop_the_batch(
    lab: Path, capsys: pytest.CaptureFixture[str], quoted: str
) -> None:
    plan(lab, bad=[(4, VACUOUS + f"missed the proof of work in pow-only fails: {quoted}")])
    code, lines = run(lab, capsys, edit("bad"), edit("fine"))
    assert code == 2 and lines[0].startswith("could not run (exit 4: ")
    assert lines[1] == "survives (exit 0)"


def test_malformed_quote_is_no_evidence_in_either_field(recwarn: pytest.WarningsRecorder) -> None:
    for quoted in (*NOT_REPR, repr(FAST_WORK).replace("NO", r"\x4eO"), f'"{FAST_WORK}"'):
        for oracle, said in ((quoted, repr(FAST_OTHER)), (repr(FAST_WORK), quoted)):
            text = VACUOUS + f"refusal diverged on short (oracle={oracle}, candidate={said})"
            assert not replay._wrong_answer(FP2_FAST, 4, text), text
    assert not recwarn.list


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize(
    "why",
    ["it's", 'a "b"', """it's "b\"""", r"a\b \x \z", "a\0\x1b\t b", "\u00e9 \u200b \U0001f600"],
)
def test_genuine_repr_is_still_evidence(why: str) -> None:
    def collapse(text: str) -> str:
        return " ".join(text.split())  # as the driver prints it

    index = collapse(misses_work(f"NO: line 9 (check, ): {why}"))
    assert replay._wrong_answer(FP2_INDEX, 4, index) == "missed proof of work"
    for pair in ((FAST_WORK, f"NO: {why} (a.rs:1:2)"), (f"NO: {why} (a.rs:1:2)", FAST_OTHER)):
        fast = collapse(refuses(*pair))
        assert replay._wrong_answer(FP2_FAST, 4, fast) == "different refusal"


def test_failing_base_is_never_a_rejection(lab: Path, capsys: pytest.CaptureFixture[str]) -> None:
    plan(lab, bad=[(4, ACCEPTS)], old=[(1, "[Errno 28] No space left on device")])
    code, (line,) = run(lab, capsys, edit("bad"))
    assert code == 2 and line.startswith("could not run (the unpatched base fails too: exit 1")


def test_credentials_are_redacted_in_every_shown_text(
    lab: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def shown(diff: str, name: str = "x.diff", repo: str = "repo") -> str:
        (lab / name).write_text(diff)
        replay.main([str(lab / repo), str(lab / name)])
        text = "".join(capsys.readouterr())
        assert "a" * 12 not in text and "X" * 12 not in text, text
        return text

    leak = ACCEPTS.replace("short", SECRET)
    bearer = "x" * 590 + " Authorization: Bearer\n" + "X" * 40
    plan(lab, bearer=[(1, bearer)], rejects=[(4, leak)], once=[(4, leak), (0, "ok")])
    assert ": could not run ([REDACTED])" in shown(edit("bearer"))
    assert ": rejected ([REDACTED])" in shown(edit("rejects"))
    assert ": could not run ([REDACTED])" in shown(edit("once"))
    assert "[REDACTED]: survives (exit 0)" in shown(edit("fine"), name=SECRET)
    # git names the file that is missing, and an exception names the clone.
    lost = edit("fine").replace("hash.rs", SECRET + ".rs")
    assert ": does not apply ([REDACTED])" in shown(lost)
    monkeypatch.setattr(replay, "_stage", Mock(side_effect=OSError(f"no {SECRET}")))
    assert ": could not run ([REDACTED])" in shown(edit("fine"))
    monkeypatch.undo()


def test_home_directory_in_a_path_is_masked(capsys: pytest.CaptureFixture[str]) -> None:
    assert replay.main(["repo", "/".join(("", "home", "someone", "none.diff"))]) == 2
    out = capsys.readouterr().out
    assert out == "[REDACTED]/none.diff: could not run (unreadable patch: FileNotFoundError)\n"


def test_gate_reasons_are_redacted(
    lab: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    refusal = GateDecision(False, Verdict.REJECTED_HOSTILE, "policy: " + SECRET)
    gate = Mock(return_value=Mock(inspect=Mock(return_value=refusal)))
    monkeypatch.setattr(replay, "PatchGuardGate", gate)
    assert run(lab, capsys, edit("fine")) == (1, ["rejected ([REDACTED])"])


def test_gate_rejects_before_any_code_runs(lab: Path, capsys: pytest.CaptureFixture[str]) -> None:
    frozen = patch("build.sh")
    code, lines = run(lab, capsys, edit("std::process::exit(0);"), frozen, "not a diff\n")
    assert code == 1 and all(x.startswith("rejected (gate: ") for x in lines), lines
    assert not bench_runs(lab)


def test_missing_repo_pin_or_patch_could_not_run(
    lab: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    good = lab / "good.diff"
    good.write_text(edit("fine"))
    for repo, path in ((lab / "none", good), (lab / "repo", lab / "none.diff")):
        assert replay.main([str(repo), str(path)]) == 2
        assert ": could not run (" in capsys.readouterr().out
    monkeypatch.setitem(replay.fp2.SPEC_PINS, FP2_INDEX, "0" * 64)
    assert replay.main([str(lab / "repo"), str(good)]) == 2
    assert "does not match the reviewed pin" in capsys.readouterr().out
    assert not bench_runs(lab)


def test_bench_sees_the_callers_toolchain(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    script = "import os, sys; sys.exit(os.environ['RUSTUP_HOME'] + ' ' + os.environ['PATH'])"
    pinned_fixture(tmp_path, monkeypatch, FP2_INDEX, script)
    monkeypatch.setenv("RUSTUP_HOME", "/toolchains")
    monkeypatch.setenv("PATH", "/usr/bin:/bin:/extra")
    _, (line,) = run(tmp_path, capsys, edit("fine"))
    assert "/toolchains /usr/bin:/bin:/extra" in line


def test_help_states_the_limits(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        replay.main(["--help"])
    text = " ".join(capsys.readouterr().out.split())
    assert "isolated Witness or a disposable VM" in text
    assert "one sampled pass, not proof: the bench draws random probes" in text
    assert "Repeat the replay several times before relying on it" in text
    assert "redacted on a best effort basis" in text
    assert "that this script recognizes as proof of a wrong answer" in text
    assert "A refusal that may be a cut piece of the correct one is not proof" in text
    assert "This neither clears the patch nor proves it bad" in text
