"""Loss-curve CLI: verified export, tamper detection, atomic replacement and safe triage output."""

import fcntl
import importlib.util
import io
import json
import os
import subprocess
import sys
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from swarmlab.contracts import MetricDirection, Verdict
from swarmlab.telemetry.loss_curve_inbox import (
    DashboardLeakError,
    DecisionCategory,
    DecisionInbox,
    DecisionItem,
    DecisionStatus,
    FrontierPoint,
    FrontierSeries,
    LossCurveDashboard,
    MetricSpec,
    RunKind,
    decision_receipt,
)
from test_loss_curve_bridge import KEY, OTHER, Run
from test_loss_curve_ingestor import dump, jsonl, named, oracle, row

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "export_loss_curve_dashboard.py"
NOW = datetime(2026, 1, 5, 12, tzinfo=UTC)
NAMES = {"dashboard.json", "decision-inbox.json", "index.html"}
# Joined here so that no scanner takes this file for a leak.
SECRET = "sk" + "-ant-" + "Zq7" * 8
HOME = "/" + "home/someone/notes.txt"


def _load_script() -> ModuleType:
    name = "swarmlab_test_export_loss_curve"
    spec = importlib.util.spec_from_file_location(name, SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


m = _load_script()


def item(name: str, **changes: Any) -> DecisionItem:
    fields: dict[str, Any] = {
        "item_id": name,
        "category": DecisionCategory.SPEC_TRADEOFF,
        "urgency": 2,
        "title": f"Decide {name}",
        "recommendation": "Accept the weaker bound.",
        "impact": "Unblocks two lanes.",
        "cost_usd_micros": 1_500_000,
        "created_at": NOW,
    }
    return DecisionItem(**{**fields, **changes})


def board(*items: DecisionItem, **changes: Any) -> LossCurveDashboard:
    metric = MetricSpec(name="loss", direction=MetricDirection.MINIMIZE, baseline=10.0, target=0.0)
    series = FrontierSeries(
        series_id="full",
        run_kind=RunKind.REPEAT_TASK,
        ablation_group="full",
        model_version="model-a",
        metric=metric,
        points=(FrontierPoint(point_id="a", verdict=Verdict.FAIL, usd=1.0),),
    )
    fields: dict[str, Any] = {
        "title": "Nightly",
        "source": "Test.",
        "as_of": NOW,
        "series": (series,),
        "inbox": DecisionInbox(items=items),
    }
    return LossCurveDashboard(**{**fields, **changes})


def publish(root: Path, *items: DecisionItem, name: str = "bundle") -> Path:
    m.publish_bundle(m.render_bundle(board(*items)), root / name)
    return root / name


def content(path: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in path.iterdir()}


def leftovers(root: Path) -> list[str]:
    return [p.name for p in root.iterdir() if p.name.startswith(".loss-curve-")]


def open_fds() -> int:
    return len(os.listdir("/proc/self/fd"))


@pytest.fixture
def cli(capsys: pytest.CaptureFixture[str]) -> Callable[..., tuple[int, str, str]]:
    def call(*args: object) -> tuple[int, str, str]:
        code = m.main([str(arg) for arg in args])
        shown = capsys.readouterr()
        return code, shown.out, shown.err

    return call


type Cli = Callable[..., tuple[int, str, str]]


@pytest.fixture
def run(tmp_path: Path) -> Run:
    """A signed run that stopped at its budget, so one decision waits."""
    made = Run(tmp_path, cap=2.0)
    made.episode(6.0)
    made.episode()
    made.finish("cluster budget exhausted")
    return made


def live(run: Run) -> tuple[object, ...]:
    return ("--run-dir", run.path, "--target", 0, "--witness-pubkey", KEY)


def artifacts(root: Path, *rows: dict[str, Any], receipts: bytes | None = None) -> Path:
    root.mkdir()
    (root / "episodes.jsonl").write_bytes(jsonl(*rows))
    if receipts is not None:
        (root / "receipts.jsonl").write_bytes(receipts)
    return root


# Export --------------------------------------------------------------------


def test_live_run_to_verified_bundle_to_queue(tmp_path: Path, run: Run, cli: Cli) -> None:
    out = tmp_path / "out"
    code, shown, err = cli("export", *live(run), "--out-dir", out, "--print-inbox", "--json")
    report = json.loads(shown)
    assert (code, err) == (0, "")
    assert (report["attempts"], report["pending"], len(report["inbox"])) == (2, 1, 1)
    assert set(content(out)) == NAMES == set(report["files"])
    assert {p.stat().st_mode & 0o777 for p in out.iterdir()} == {0o644}
    assert out.stat().st_mode & 0o777 == 0o755
    code, shown, _ = cli("verify", "--bundle-dir", out, "--json")
    assert code == 0 and json.loads(shown)["files"] == report["files"]
    code, shown, _ = cli("inbox", "--bundle-dir", out)
    assert code == 0 and "P1: 1" in shown and "the run stopped at its $2.00 budget" in shown
    assert cli("inbox", *live(run))[1] == shown
    assert not leftovers(tmp_path)


def test_export_is_deterministic(tmp_path: Path, run: Run, cli: Cli) -> None:
    for name in ("a", "b"):
        assert cli("export", *live(run), "--out-dir", tmp_path / name)[0] == 0
    assert content(tmp_path / "a") == content(tmp_path / "b")


def test_transfer_runs_get_their_own_goal(tmp_path: Path, run: Run, cli: Cli) -> None:
    args = ("--transfer-run-dir", f"swarm={run.path}", "--transfer-target", 0)
    out = tmp_path / "out"
    assert cli("export", *args, "--out-dir", out)[0] == 0
    (series,) = m.read_bundle(out)[0].series
    assert series.run_kind is RunKind.TRANSFER


def test_artifact_dirs_with_and_without_receipts(tmp_path: Path, cli: Cli) -> None:
    proof = oracle()
    signed = artifacts(tmp_path / "signed", named(proof), receipts=dump(proof))
    assert cli("export", "--artifact-dir", signed, "--out-dir", tmp_path / "a")[0] == 0
    assert m.read_bundle(tmp_path / "a")[0].series[0].best_verified_oracle() == 3.0
    plain = artifacts(tmp_path / "plain", row("a", 5.0))
    args = ("--artifact-dir", plain, "--out-dir", tmp_path / "b")
    assert "as-of: no input holds a time" in cli("export", *args)[2]
    assert cli("export", *args, "--as-of", NOW.isoformat())[0] == 0


def test_unreadable_receipts_are_not_skipped(tmp_path: Path, cli: Cli) -> None:
    folder = artifacts(tmp_path / "in", row("a", 5.0))
    (folder / "receipts.jsonl").symlink_to(tmp_path / "missing")
    args = ("--artifact-dir", folder, "--as-of", NOW.isoformat(), "--out-dir", tmp_path / "out")
    code, _, err = cli("export", *args)
    assert code == 2 and "receipts" in err
    assert not (tmp_path / "out").exists()


def test_decisions_carry_over_through_the_inbox_file(tmp_path: Path, run: Run, cli: Cli) -> None:
    out = tmp_path / "out"
    assert cli("export", *live(run), "--out-dir", out)[0] == 0
    (pending,) = m.read_bundle(out)[0].inbox.items
    receipt = json.loads(decision_receipt(pending, DecisionStatus.APPROVED))
    log = tmp_path / "log.jsonl"
    log.write_text(json.dumps({"at": "2026-01-06T00:00:00+00:00", "receipt": receipt}) + "\n")
    old = ("--inbox-decisions", out / "decision-inbox.json")
    assert cli("export", *live(run), *old, "--apply-receipts", log, "--out-dir", out)[0] == 0
    # The alias, and an export over the very bundle that the inbox comes from.
    old = ("--decisions-json", out / "decision-inbox.json")
    assert cli("export", *live(run), *old, "--out-dir", out)[0] == 0
    (decided,) = m.read_bundle(out)[0].inbox.items
    assert decided.status is DecisionStatus.APPROVED
    assert cli("inbox", "--bundle-dir", out, "--fail-on-pending")[0] == 0


@pytest.mark.parametrize("bad", ["key", "corrupt", "secret", "home", "nan", "inside"])
def test_refused_export_leaves_the_old_bundle(tmp_path: Path, run: Run, cli: Cli, bad: str) -> None:
    out = publish(tmp_path, item("old"))
    before, args, expected = content(out), list(live(run)), 2
    if bad == "key":
        args[-1] = OTHER.public_key_hex
    elif bad == "corrupt":
        run.db.write_bytes(b"private garbage")
    elif bad in ("secret", "home"):
        args += ["--source", f"see {SECRET if bad == 'secret' else HOME}"]
        expected = 3
    elif bad == "nan":
        args[3] = "nan"
    elif bad == "inside":
        out = run.path / "out"
    code, shown, err = cli("export", *args, "--out-dir", out, "--json")
    assert code == expected and json.loads(shown)["ok"] is False
    for private in (str(tmp_path), SECRET, HOME, "garbage"):
        assert private not in shown + err
    assert content(tmp_path / "bundle") == before
    assert not (run.path / "out").exists() and not leftovers(tmp_path)


def test_input_count_is_bounded(tmp_path: Path, cli: Cli) -> None:
    for option, extra in (("--run-dir", ("--target", 0)), ("--artifact-dir", ())):
        many = [part for _ in range(17) for part in (option, tmp_path / "missing")]
        code, _, err = cli("export", *many, *extra, "--out-dir", tmp_path / "out")
        assert code == 2 and "more than 16 directories" in err


@pytest.mark.parametrize(
    "args",
    [
        ("export", "--out-dir", "o"),
        ("export", "--run-dir", "r", "--out-dir", "o"),
        ("export", "--target", "0", "--artifact-dir", "a", "--out-dir", "o"),
        ("export", "--run-dir", "r", "--target", "0", "--artifact-dir", "a", "--out-dir", "o"),
        ("export", "--run-dir", "r", "--target", "0", "--transfer-target", "0", "--out-dir", "o"),
        *(
            ("export", f"--{used}run-dir", "r", f"--{used}target", "0", *extra, "--out-dir", "o")
            for used, idle in (("", "transfer-"), ("transfer-", ""))
            for extra in (
                (f"--{idle}baseline", "1"),
                (f"--{idle}metric-name", "loss"),
                (f"--{idle}direction", "minimize"),
                (f"--{idle}unit", ""),
            )
        ),
        ("export", "--artifact-dir", "a", "--ledger-only", "--out-dir", "o"),
        ("export", "--artifact-dir", "a"),
        ("export", "--artifact-dir", "", "--out-dir", "o"),
        ("export", "--run-dir", "arm=", "--target", "0", "--out-dir", "o"),
        ("inbox",),
        ("inbox", "--bundle-dir", "b", "--artifact-dir", "a"),
        ("inbox", "--bundle-dir", "b", "--title", "ignored"),
        ("verify",),
    ],
)
def test_ambiguous_arguments_are_refused(args: tuple[str, ...]) -> None:
    with pytest.raises(SystemExit) as caught:
        m.main(args)
    assert caught.value.code == 2


# Publication ---------------------------------------------------------------


def test_replacement_keeps_directory_permissions(tmp_path: Path) -> None:
    out = publish(tmp_path, item("old"))
    out.chmod(0o750)
    publish(tmp_path, item("new"))
    assert m.read_bundle(out)[0].inbox.items[0].item_id == "new"
    assert out.stat().st_mode & 0o777 == 0o750
    assert not leftovers(tmp_path)


def test_file_mode_does_not_depend_on_the_umask(tmp_path: Path) -> None:
    old = os.umask(0o077)
    try:
        out = publish(tmp_path)
    finally:
        os.umask(old)
    assert {p.stat().st_mode & 0o777 for p in out.iterdir()} == {0o644}


def test_only_a_bundle_is_replaced(tmp_path: Path) -> None:
    real = publish(tmp_path, name="real")
    before = content(real)
    (tmp_path / "link").symlink_to(real)
    (tmp_path / "file").write_text("keep")
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "notes.txt").write_text("keep")
    (tmp_path / "linked").mkdir()
    (tmp_path / "linked" / "index.html").symlink_to(tmp_path / "file")
    # Only names that a bundle has, but not a complete bundle that passes verify.
    foreign: dict[str, dict[str, bytes]] = {
        "empty": {},
        "site": {"index.html": b"<p>my page</p>"},
        "partial": {n: data for n, data in before.items() if n != "index.html"},
        "arbitrary": {n: b"keep " + n.encode() for n in NAMES},
        "edited": {**before, "index.html": before["index.html"] + b"<!-- note -->"},
    }
    for name, files in foreign.items():
        (tmp_path / name).mkdir()
        for file, data in files.items():
            (tmp_path / name / file).write_bytes(data)
    inodes = {name: (tmp_path / name).stat().st_ino for name in foreign}
    present = {p.name for p in tmp_path.iterdir()}
    paths = ("link", "file", "other", "linked", "link/new", "missing/new", "real/../new")
    for name in (*paths, *foreign):
        with pytest.raises(m.BundleError, match="output"):
            publish(tmp_path, item("new"), name=name)
    assert {name: content(tmp_path / name) for name in foreign} == foreign
    assert {name: (tmp_path / name).stat().st_ino for name in foreign} == inodes
    assert content(real) == before
    assert (tmp_path / "file").read_text() == "keep"
    assert (tmp_path / "other" / "notes.txt").read_text() == "keep"
    assert {p.name for p in tmp_path.iterdir()} == present
    publish(tmp_path, item("new"), name="real")
    assert m.read_bundle(real)[0].inbox.items[0].item_id == "new"
    assert {p.name for p in tmp_path.iterdir()} == present


@pytest.mark.parametrize("existing", [True, False])
@pytest.mark.parametrize("broken", ["_write_files", "check_bundle", "_rename"])
def test_failure_before_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, broken: str, existing: bool
) -> None:
    if existing:
        publish(tmp_path, item("old"))
    before = content(tmp_path / "bundle") if existing else None
    files = m.render_bundle(board(item("new")))

    def fail(*_: object, **__: object) -> None:
        raise OSError("private detail")

    monkeypatch.setattr(m, broken, fail)
    descriptors = open_fds()
    with pytest.raises(m.BundleError, match=r"^output: cannot be written$"):
        m.publish_bundle(files, tmp_path / "bundle")
    assert open_fds() == descriptors
    assert (content(tmp_path / "bundle") if existing else None) == before
    assert (tmp_path / "bundle").exists() is existing and not leftovers(tmp_path)


def test_corruption_on_disk_is_never_published(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = publish(tmp_path, item("old"))
    before, write = content(out), m._write_files

    def corrupt(folder: int, files: dict[str, bytes]) -> None:
        write(folder, {**files, "index.html": files["index.html"][:-1]})

    monkeypatch.setattr(m, "_write_files", corrupt)
    with pytest.raises(m.BundleError, match=r"index\.html: does not match"):
        publish(tmp_path, item("new"))
    assert content(out) == before and not leftovers(tmp_path)


@pytest.mark.parametrize("existing", [True, False])
def test_failure_after_the_exchange_is_rolled_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, existing: bool
) -> None:
    out = tmp_path / "bundle"
    if existing:
        publish(tmp_path, item("old"))
    before, rename = content(out) if existing else None, m._rename
    calls = list[str]()

    def tamper(parent: int, source: str, target: str, *, exchange: bool) -> None:
        rename(parent, source, target, exchange=exchange)
        calls.append(target)
        if len(calls) == 1:
            (out / "index.html").write_text("tampered")

    monkeypatch.setattr(m, "_rename", tamper)
    with pytest.raises(m.BundleError, match="changed during the export"):
        publish(tmp_path, item("new"))
    assert len(calls) == 2
    assert (content(out) if existing else None) == before and out.exists() is existing
    assert not leftovers(tmp_path)


def test_file_added_to_the_old_bundle_meanwhile_survives(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out, rename = publish(tmp_path, item("old")), m._rename

    def add(parent: int, source: str, target: str, *, exchange: bool) -> None:
        if target == "bundle":
            (out / "notes.txt").write_text("keep")
        rename(parent, source, target, exchange=exchange)

    monkeypatch.setattr(m, "_rename", add)
    with pytest.raises(m.BundleError, match="not part of a bundle"):
        publish(tmp_path, item("new"))
    assert (out / "notes.txt").read_text() == "keep"
    assert b'"old"' in (out / "decision-inbox.json").read_bytes()
    assert not leftovers(tmp_path)


def test_old_bundle_edited_after_its_check_is_restored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out, rename = publish(tmp_path, item("old")), m._rename

    def change(parent: int, source: str, target: str, *, exchange: bool) -> None:
        if target == "bundle":
            (out / "index.html").write_bytes(b"mine")
        rename(parent, source, target, exchange=exchange)

    monkeypatch.setattr(m, "_rename", change)
    with pytest.raises(m.BundleError, match="changed during the export"):
        publish(tmp_path, item("new"))
    assert (out / "index.html").read_bytes() == b"mine"
    assert b'"old"' in (out / "decision-inbox.json").read_bytes()
    assert not leftovers(tmp_path)


@pytest.mark.parametrize("changed", ["index.html", "notes.txt"])
def test_old_bundle_changed_before_cleanup_is_kept_whole(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, changed: str
) -> None:
    out, place = publish(tmp_path, item("old")), m._place
    before = content(out)

    def late(parent: int, staging: str, *rest: Any) -> None:
        place(parent, staging, *rest)
        (tmp_path / staging / changed).write_bytes(b"mine")

    monkeypatch.setattr(m, "_place", late)
    publish(tmp_path, item("new"))
    assert m.read_bundle(out)[0].inbox.items[0].item_id == "new"
    (kept,) = leftovers(tmp_path)
    assert content(tmp_path / kept) == {**before, changed: b"mine"}


def test_old_bundle_is_kept_when_rollback_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out, rename = publish(tmp_path, item("old")), m._rename
    before = content(out)

    def once(parent: int, source: str, target: str, *, exchange: bool) -> None:
        if target != "bundle":
            raise OSError("private detail")
        rename(parent, source, target, exchange=exchange)
        (out / "index.html").write_text("tampered")

    monkeypatch.setattr(m, "_rename", once)
    with pytest.raises(m.BundleError, match="cannot be restored"):
        publish(tmp_path, item("new"))
    (kept,) = leftovers(tmp_path)
    assert content(tmp_path / kept) == before


def test_new_output_is_not_overwritten_in_a_race(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write = m._write_files

    def race(folder: int, files: dict[str, bytes]) -> None:
        write(folder, files)
        (tmp_path / "bundle").mkdir()

    monkeypatch.setattr(m, "_write_files", race)
    with pytest.raises(m.BundleError, match="cannot be written"):
        publish(tmp_path)
    assert not content(tmp_path / "bundle") and not leftovers(tmp_path)


def test_exports_take_turns(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out = publish(tmp_path, item("old"))
    before = content(out)
    monkeypatch.setattr(m, "LOCK_TRIES", 2)
    holder = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(holder, fcntl.LOCK_EX)
        with pytest.raises(m.BundleError, match="another export is running"):
            publish(tmp_path, item("new"))
    finally:
        os.close(holder)
    assert content(out) == before and not leftovers(tmp_path)
    publish(tmp_path, item("new"))
    assert content(out) != before


# Verify --------------------------------------------------------------------


def edit(path: Path, old: str, new: str) -> None:
    text = path.read_text()
    assert old in text
    path.write_text(text.replace(old, new, 1))


@pytest.mark.parametrize(
    ("name", "old", "new", "reason"),
    [
        ("dashboard.json", '"pending": 1', '"pending": 0', "does not match its own data"),
        ("dashboard.json", '"usd": 1.0', '"usd": NaN', "invalid JSON"),
        ("dashboard.json", '"usd": 1.0', '"usd": 1e999', "invalid JSON"),
        ("dashboard.json", '"usd": 1.0', '"usd": 1.0, "usd": 1.0', "invalid JSON"),
        ("dashboard.json", '"usd": 1.0', '"usd": -1.0', "invalid dashboard.json"),
        ("dashboard.json", '"usd": 1.0', '"private": 1.0', "invalid dashboard.json"),
        ("dashboard.json", "inbox/v1", "inbox/v2", "unknown schema"),
        ("decision-inbox.json", '"urgency": 2', '"urgency": 3', "decision-inbox.json: does not"),
        ("decision-inbox.json", "\n", "", "decision-inbox.json: does not"),
        ("index.html", "default-src 'none'", "default-src *", "index.html: does not"),
        ("index.html", "Decide one", "Decide two", "index.html: does not"),
    ],
)
def test_any_edit_is_refused(
    tmp_path: Path, cli: Cli, name: str, old: str, new: str, reason: str
) -> None:
    out = publish(tmp_path, item("one"))
    edit(out / name, old, new)
    for command in ("verify", "inbox"):
        code, shown, err = cli(command, "--bundle-dir", out)
        assert (code, shown) == (2, "") and reason in err and "private" not in err


def test_consistent_files_of_another_bundle_are_refused(tmp_path: Path, cli: Cli) -> None:
    one, two = publish(tmp_path, item("one")), publish(tmp_path, item("two"), name="two")
    (one / "decision-inbox.json").write_bytes((two / "decision-inbox.json").read_bytes())
    assert cli("verify", "--bundle-dir", one)[0] == 2


@pytest.mark.parametrize("private", [SECRET, HOME])
def test_planted_secret_is_refused_and_not_repeated(tmp_path: Path, cli: Cli, private: str) -> None:
    out = publish(tmp_path, item("one"))
    edit(out / "dashboard.json", "Accept the weaker bound.", f"Use {private}")
    code, shown, err = cli("verify", "--bundle-dir", out, "--json")
    assert code == 3 and private not in shown + err
    with pytest.raises(DashboardLeakError):
        m.render_bundle(board(item("one", recommendation=f"Use {private}")))


@pytest.mark.parametrize("kind", ["symlink", "fifo", "directory", "missing", "extra", "large"])
def test_only_plain_bounded_files_are_read(
    tmp_path: Path, cli: Cli, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    out = publish(tmp_path)
    page = out / "index.html"
    if kind == "extra":
        (out / "extra.txt").touch()
    elif kind == "large":
        monkeypatch.setitem(m.FILE_LIMITS, "index.html", page.stat().st_size - 1)
    else:
        page.rename(tmp_path / "moved.html")
        if kind == "symlink":
            page.symlink_to(tmp_path / "moved.html")
        elif kind == "fifo":
            os.mkfifo(page)
        elif kind == "directory":
            page.mkdir()
    before = open_fds()
    for _ in range(3):
        code, _, err = cli("verify", "--bundle-dir", out)
        assert code == 2 and str(tmp_path) not in err
    assert open_fds() == before


@pytest.mark.parametrize("kind", ["symlink", "fifo", "directory"])
def test_reader_refuses_special_files_itself(tmp_path: Path, kind: str) -> None:
    """The directory check comes first, but the file can still be swapped after it."""
    path = tmp_path / "index.html"
    if kind == "symlink":
        (tmp_path / "real").touch()
        path.symlink_to(tmp_path / "real")
    elif kind == "fifo":
        os.mkfifo(path)
    else:
        path.mkdir()
    folder = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        before = open_fds()
        with pytest.raises(m.BundleError, match=r"index\.html"):
            m._read_file(folder, "index.html")
        assert open_fds() == before
    finally:
        os.close(folder)


def test_symlinked_bundle_directory_is_refused(tmp_path: Path, cli: Cli) -> None:
    real = publish(tmp_path, name="real")
    (tmp_path / "link").symlink_to(real)
    (tmp_path / "up").symlink_to(tmp_path)
    for path in (tmp_path / "link", tmp_path / "up" / "real", tmp_path / "missing"):
        assert cli("verify", "--bundle-dir", path)[0] == 2
    assert cli("verify", "--bundle-dir", real)[0] == 0


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("default-src 'none'", "default-src *"),
        ("script-src 'sha256-", "script-src 'unsafe-inline' 'sha256-"),
        ("Content-Security-Policy", "refresh"),
        ('Policy" content=', 'Policy" content="default-src *" content='),
        ("<meta http-equiv=", '<meta http-equiv="refresh" http-equiv='),
        ("</header>", '</header><img src="https://example.com/x">'),
        ("</header>", '</header><p onclick="x()">'),
        ("</header>", "</header><script>x()</script>"),
        ('"use strict";', ""),
        ("<title>", '<meta http-equiv="refresh" content="0"><title>'),
    ],
)
def test_policy_check_stands_on_its_own(old: str, new: str) -> None:
    text = m.render_bundle(board(item("one")))["index.html"].decode()
    m._check_policy(text)
    assert old in text
    with pytest.raises(m.BundleError, match=r"index\.html"):
        m._check_policy(text.replace(old, new, 1))


# Inbox ---------------------------------------------------------------------


def queue(root: Path) -> Path:
    later = NOW + timedelta(hours=1)
    done: dict[str, Any] = {"decided_at": later, "revision": 1, "last_transition_ts": later}
    return publish(
        root,
        item("low", urgency=3),
        item("top", urgency=0, command="swarmlab run --go", deadline=later),
        item("middle"),
        item("parked", urgency=0, status=DecisionStatus.DEFERRED, **done),
        item("done", urgency=1, status=DecisionStatus.REJECTED, decision_note="No.", **done),
    )


def test_queue_is_grouped_by_urgency(tmp_path: Path, cli: Cli) -> None:
    out = queue(tmp_path)
    code, shown, _ = cli("inbox", "--bundle-dir", out)
    assert code == 0 and shown.startswith("Pending decisions: 3 ($4.50)")
    order = [shown.index(text) for text in ("P0", "Decide top", "P2", "Decide middle", "P3")]
    assert order == sorted(order)
    assert "run:    swarmlab run --go" in shown and "due:    2026-01-05T13:00:00" in shown
    assert "parked" not in shown and "done" not in shown and "P1" not in shown
    everything = cli("inbox", "--bundle-dir", out, "--all")[1]
    assert "status: deferred" in everything and "status: rejected" in everything


def test_queue_json_and_exit_codes(tmp_path: Path, cli: Cli) -> None:
    out = queue(tmp_path)
    code, shown, err = cli("inbox", "--bundle-dir", out, "--json", "--fail-on-pending")
    report = json.loads(shown)
    assert (code, err, report["pending"]) == (4, "", 3)
    assert [i["item_id"] for i in report["items"]] == ["top", "middle", "low"]
    by_id = {i.item_id: i for i in m.read_bundle(out)[0].inbox.items}
    assert all(i["item_sha256"] == by_id[i["item_id"]].sha256() for i in report["items"])
    assert len(json.loads(cli("inbox", "--bundle-dir", out, "--json", "--all")[1])["items"]) == 5
    empty = publish(tmp_path, name="empty")
    assert cli("inbox", "--bundle-dir", empty, "--fail-on-pending")[0] == 0
    # A refused bundle must not look like a pending decision, or like none.
    edit(out / "index.html", "Decide top", "Decide pot")
    assert cli("inbox", "--bundle-dir", out, "--fail-on-pending")[0] == 2


def test_terminal_controls_are_escaped(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    hostile = "a\x1b[2J\x07\x9b31m\r\nb\x7f\u202e\u200b\u2028\ud800 \u00e9"
    assert m.safe_text(hostile) == (
        r"a\x1b[2J\x07\x9b31m\r\nb\x7f\u202e\u200b\u2028\ud800" + " \u00e9"
    )
    # The models refuse such text already. Printing must not depend on that.
    title = hostile.replace("\ud800", "")  # Cannot be hashed, so it never gets this far.
    forged = item("one").model_copy(update={"title": title, "command": "ls\x1b]0;x\x07"})
    inbox = DecisionInbox().model_copy(update={"items": (forged,)})
    report = m._queue(board().model_copy(update={"inbox": inbox}), True)

    def forge(_: object) -> object:
        return report

    monkeypatch.setitem(m._COMMANDS, "verify", forge)
    assert m.main(["verify", "--bundle-dir", "unused"]) == 0
    shown = capsys.readouterr().out
    assert "\\x1b[2J" in shown
    assert all(char == "\n" or char.isprintable() for char in shown)
    assert len(shown.splitlines()) == len(report.lines)
    assert m.main(["verify", "--bundle-dir", "unused", "--json"]) == 0
    shown = capsys.readouterr().out
    assert shown.strip().isprintable() and json.loads(shown)["items"][0]["title"] == title


def test_errors_print_in_any_encoding(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(_: object) -> object:
        raise m.BundleError("caf\u00e9\x1b")

    raw = io.BytesIO()
    monkeypatch.setitem(m._COMMANDS, "verify", refuse)
    monkeypatch.setattr(sys, "stderr", io.TextIOWrapper(raw, "ascii", "strict", write_through=True))
    assert m.main(["verify", "--bundle-dir", "unused"]) == 2
    assert raw.getvalue() == b"error: caf\\xe9\\x1b\n"


# Process -------------------------------------------------------------------


def test_runs_as_a_script(tmp_path: Path) -> None:
    out = publish(tmp_path, item("one", title="Decide \u00e9"))
    done = subprocess.run(
        [sys.executable, "-B", str(SCRIPT), "inbox", "--bundle-dir", str(out), "--fail-on-pending"],
        env={"PYTHONDONTWRITEBYTECODE": "1", "PYTHONIOENCODING": "ascii"},
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert (done.returncode, done.stderr) == (4, "")
    assert "Decide \\xe9" in done.stdout
