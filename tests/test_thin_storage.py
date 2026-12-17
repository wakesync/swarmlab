"""Exercise kernel effect ordering without host device privileges."""

import json
import os
import stat
from pathlib import Path
from unittest.mock import Mock

import pytest

from swarmlab.sandbox import thin_storage as thin
from swarmlab.sandbox.firecracker import FirecrackerInteractiveSession

STATUS = "0 4096 thin-pool 4 1/100 2/100 - rw no_discard_passdown queue_if_no_space - 1024"


class Kernel:
    def __init__(self) -> None:
        self.ids: set[int] = set()
        self.maps = {"test": "pool-uuid"}
        self.status = STATUS
        self.busy = False
        self.fail = ""
        self.history: list[list[str]] = []

    def __call__(self, args: list[str]) -> str:
        self.history.append(args)
        op = args[1] if args[0] == "dmsetup" else args[0]
        if op == self.fail:
            raise OSError("injected")
        if op == "status":
            return self.status
        if op == "info":
            return self.maps[args[-1]] + (
                f":253:{args[-1].split('-')[-1]}" if "--separator" in args else ""
            )
        if op == "ls":
            return "\n".join(
                f"{name} (253:{name.split('-')[-1] if name != 'test' else 0})" for name in self.maps
            )
        if op == "message":
            cmd, key, *rest = args[-1].split()
            i = int(key)
            if cmd == "delete":
                assert f"swl-test-{i}" not in self.maps
                self.ids.remove(i)
            else:
                if cmd == "create_snap":
                    assert int(rest[0]) in self.ids and f"swl-test-{rest[0]}" not in self.maps
                else:
                    assert cmd == "create_thin"
                assert i not in self.ids
                self.ids.add(i)
        elif op == "create":
            assert int(args[-1].split()[-1]) in self.ids
            self.maps[args[2]] = args[4]
        elif op == "remove":
            if self.busy:
                raise OSError(16, "busy")
            del self.maps[args[2]]
        else:
            assert op == "dd" and "conv=nocreat,fsync" in args
            return "4096 bytes copied"
        return ""


@pytest.fixture
def env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[thin.DmThinPool, Kernel, Path, Mock]:
    k = Kernel()

    def dev(path: Path) -> int:
        return os.makedev(253, int(path.name.split("-")[-1]))

    entries: dict[Path, int] = {}
    original = Path.lstat

    def jail_stat(path: Path) -> os.stat_result:
        if path in entries and not path.exists():
            return Mock(st_mode=stat.S_IFBLK, st_rdev=entries[path])
        return original(path)

    def stage(src: Path, dst: Path, uid: int, gid: int) -> None:
        entries[dst] = dev(src)

    node = Mock(side_effect=stage)
    monkeypatch.setattr(Path, "lstat", jail_stat)
    monkeypatch.setattr(thin, "block_id", dev)
    monkeypatch.setattr(thin, "expose", node)
    image = tmp_path / "disk"
    image.write_bytes(bytes(4096))
    pool = thin.DmThinPool(thin.ThinPoolConfig("test", tmp_path / "journal"), k, initialize=True)
    return pool, k, image, node


type Env = tuple[thin.DmThinPool, Kernel, Path, Mock]


@pytest.mark.parametrize(
    "status",
    [
        "",
        "0 1 thin-pool Fail",
        STATUS.replace("4096", "+4096"),
        STATUS.replace("2/100", "٢/100"),
        STATUS.replace("rw", "ro"),
        STATUS.replace("1/100", "75/100"),
        STATUS.replace("2/100", "85/100"),
        STATUS.replace("2/100", "0/0"),
        STATUS.replace(" - 1024", " needs_check 1024"),
        STATUS + "\n" + STATUS,
    ],
)
def test_pressure(env: Env, status: str) -> None:
    p, k, image, node = env
    b = p.import_base(image)
    k.status = status
    with pytest.raises(ValueError):
        p.import_base(image)
    with pytest.raises(ValueError):
        p.snapshot(b, "guest", image.parent / "work.ext4", 10, 10)
    assert k.ids == {b}
    node.assert_not_called()


def test_quarantine(env: Env) -> None:
    p, k, image, node = env
    b = p.import_base(image)
    target = image.parent / "work.ext4"
    i = p.snapshot(b, "guest", target, 10, 11)
    node.assert_called_once_with(Path("/dev/mapper/swl-test-2"), target, 10, 11)
    with pytest.raises(ValueError):
        p.release(b)
    k.busy = True
    assert not p.release(i)
    assert p.state.get(i).phase == "quarantined" and p.state.get(b).refs == 1
    assert p.sweep() == () and k.ids == {b, i}
    with pytest.raises(ValueError):
        p.snapshot(b, "guest", image.parent / "other" / "work.ext4", 10, 11)
    k.busy = False
    assert p.sweep() == (i,)
    assert p.release(b) and not k.ids


@pytest.mark.parametrize("fail", ["dd", "create", "node"])
def test_partial(env: Env, fail: str) -> None:
    p, k, image, node = env
    if fail == "dd":
        k.fail = fail
        with pytest.raises(OSError):
            p.import_base(image)
        assert not k.ids
    else:
        b = p.import_base(image)
        k.fail = fail
        node.side_effect = OSError("node")
        with pytest.raises(OSError):
            p.snapshot(b, "guest", image.parent / "work.ext4", 10, 11)
        assert k.ids == {b} and p.state.get(b).refs == 0
    assert list(k.maps) == ["test"]


def test_restart(env: Env) -> None:
    p, k, image, _ = env
    b = p.import_base(image)
    target = image.parent / "work.ext4"
    i = p.snapshot(b, "guest", target, 10, 11)
    with pytest.raises(BlockingIOError):
        thin.DmThinPool(p.config, k)
    p.close()
    k.busy = True
    q = thin.DmThinPool(p.config, k)
    assert q.state.get(i).phase == "quarantined" and k.ids == {b, i}
    q.close()
    k.busy = False
    r = thin.DmThinPool(p.config, k)
    assert k.ids == {b} and r.snapshot(b, "guest", target, 10, 11) > i


def test_ambiguous_create(env: Env) -> None:
    p, k, image, _ = env
    k.fail = "message"
    with pytest.raises(OSError):
        p.import_base(image)
    k.fail = ""
    assert p.sweep() == () and p.import_base(image) == 2
    assert not any(a[-1] == "delete 1" for a in k.history)


@pytest.mark.parametrize("dirty", [False, True])
def test_session(env: Env, dirty: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    p, k, image, node = env
    b = p.import_base(image)
    vm = FirecrackerInteractiveSession(
        "testvm",
        image.parent,
        Path("/bin/true"),
        image,
        image,
        1,
        128,
        None,
        jailer=Path("/bin/true"),
        jailer_uid=9876,
        jailer_gid=9876,
        cgroup_root=image.parent / "cg",
    )
    vm.run_dir.mkdir(parents=True)
    assert vm.stage_work_disk_thin(p, b) == vm.run_dir / "work.ext4"
    node.assert_called_once()
    target = vm.run_dir / "work.ext4"
    if dirty:
        monkeypatch.setattr(
            "swarmlab.sandbox.firecracker._remove_empty_cgroup", Mock(return_value=False)
        )
        k.busy = True
        target.touch()
        real_lstat = Path.lstat

        def fake_lstat(path: Path) -> os.stat_result:
            if path == target:
                return Mock(st_mode=stat.S_IFBLK, st_rdev=os.makedev(253, 2))
            return real_lstat(path)

        monkeypatch.setattr(Path, "lstat", fake_lstat)
        k.history.clear()
    vm.close()
    assert vm.teardown_clean != dirty
    if dirty:
        assert target.exists() and not k.history and p.state.get(2).phase == "tearing_down"
        assert json.loads(p.path.read_text())["devices"][1]["phase"] == "tearing_down"
        assert not p.sweep() and p.state.get(2).phase == "quarantined"
        k.busy = False
        assert (
            p.sweep() == (2,) and not target.exists() and not p.nodes and p.state.get(b).refs == 0
        )
        assert "swl-test-2" not in k.maps and not any(d.owner for d in p.state.devices)
    assert k.ids == {b}


@pytest.mark.parametrize(
    "field",
    ["refs", "owner", "phase", "id", "next_id", "nodes", "confirmed", "sizes", "unknown", "parent"],
)
def test_invalid_journal(env: Env, field: str) -> None:
    p, k, image, _ = env
    b = p.import_base(image)
    p.snapshot(b, "guest", image.parent / "work.ext4", 10, 11)
    p.snapshot(b, "second", image.parent / "second" / "work.ext4", 10, 11)
    p.close()
    raw = json.loads(p.path.read_text())
    base, child, other = raw["devices"]
    match field:
        case "refs":
            base["refs"] = 0
        case "owner":
            other["owner"] = child["owner"]
        case "phase":
            child["phase"] = "unknown"
        case "id":
            base["id"] = True
        case "next_id":
            raw[field] = 3
        case "nodes":
            raw[field].pop("3")
        case "confirmed":
            raw[field].remove(2)
        case "sizes":
            raw[field]["1"] = 0
        case "unknown":
            raw[field] = 0
        case "parent":
            child[field] = 99
        case _:
            raise AssertionError(field)
    p.path.write_text(json.dumps(raw))
    k.busy = True
    k.history.clear()
    with pytest.raises(ValueError):
        thin.DmThinPool(p.config, k)
    assert not k.history


@pytest.mark.parametrize("missing", [False, True])
def test_bad_mapper(env: Env, missing: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    p, k, image, _ = env
    monkeypatch.undo()
    original = thin.block_id

    def probe(path: Path) -> int:
        return original(image.with_name("missing") if missing else image)

    monkeypatch.setattr(thin, "block_id", probe)
    with pytest.raises((ValueError, FileNotFoundError)):
        p.import_base(image)
    assert not k.ids and not p.state.devices and not any(a[0] == "dd" for a in k.history)


def test_stale_node(env: Env) -> None:
    p, k, image, _ = env
    k.maps["swl-test-1-2"] = "other"
    b = p.import_base(image)
    node = image.parent / "work.ext4"
    i = p.snapshot(b, "guest", node, 10, 11)
    node.write_text("foreign")
    p.close()
    q = thin.DmThinPool(p.config, k)
    assert q.state.get(i).phase == "quarantined" and node.read_text() == "foreign"
    node.unlink()
    assert q.sweep() == (i,)


def test_integer_boundary(env: Env) -> None:
    p, k, image, _ = env
    p.import_base(image)
    before = p.path.read_bytes()
    with pytest.raises(ValueError):
        p.snapshot(True, "a", image.with_name("work.ext4"), 10, 11)
    with pytest.raises(ValueError):
        thin.advance(p.state, "snap", True, "a")
    with pytest.raises(ValueError):
        thin.advance(p.state, "teardown", True)
    with pytest.raises(ValueError):
        thin.advance(thin.State(True), "base")
    p.sizes[1] = True
    with pytest.raises(ValueError):
        p.save(p.state)
    assert p.path.read_bytes() == before and k.ids == {1}


def test_roundtrip(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    p, _, image, _ = env
    save = p.save

    def checked(state: thin.State) -> None:
        save(state)
        assert p.decode(p.path.read_bytes()) == (p.identity, state, p.confirmed, p.sizes, p.nodes)

    monkeypatch.setattr(p, "save", checked)
    b = p.import_base(image)
    i = p.snapshot(b, "a", image.with_name("work.ext4"), 10, 11)
    assert p.release(i) and p.release(b)


@pytest.mark.parametrize("fifo", [True, False])
def test_regular_journal(env: Env, fifo: bool) -> None:
    p, k, image, _ = env
    p.close()
    saved = p.path.rename(image.with_name("saved"))
    if fifo:
        os.mkfifo(p.path)
    else:
        p.path.symlink_to(saved)
    with pytest.raises((OSError, ValueError)):
        thin.DmThinPool(p.config, k)


@pytest.mark.parametrize("mapper", [True, False])
def test_verify_before_active(env: Env, mapper: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    p, k, image, node = env
    b = p.import_base(image)
    save = Mock(wraps=p.save)
    monkeypatch.setattr(p, "save", save)
    if mapper:
        monkeypatch.setattr(thin, "block_id", Mock(return_value=os.makedev(253, 1)))
    else:
        monkeypatch.setattr(
            Path, "lstat", Mock(return_value=Mock(st_mode=stat.S_IFBLK, st_rdev=os.makedev(253, 1)))
        )
    with pytest.raises(ValueError, match="mismatch"):
        p.snapshot(b, "a", image.with_name("work.ext4"), 10, 11)
    assert node.call_count == int(not mapper)
    assert all(d.phase != "active" for call in save.call_args_list for d in call.args[0].devices)
    assert k.ids == {b} and not p.state.get(b).refs


def test_foreign_sibling(env: Env) -> None:
    p, k, image, _ = env
    b = p.import_base(image)
    for owner in ("a", "b"):
        p.retire(p.snapshot(b, owner, image.parent / owner / "work.ext4", 10, 11))
    k.maps[p.name(2)] = "foreign"
    assert p.sweep() == (3,)
    assert p.state.get(2).phase == "quarantined" and k.ids == {1, 2}


def test_capture_block_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from swarmlab.sandbox.firecracker import FirecrackerSnapshotPool

    vm = Mock(run_dir=tmp_path)
    monkeypatch.setattr(Path, "stat", Mock(return_value=Mock(st_mode=stat.S_IFBLK)))
    with pytest.raises(ValueError, match="block device"):
        FirecrackerSnapshotPool._snapshot(Mock(), vm, "key", "digest")
    vm.api.assert_not_called()
