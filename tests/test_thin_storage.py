"""Exercise kernel effect ordering without host device privileges."""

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
            return self.maps[args[-1]]
        if op == "ls":
            return "\n".join(f"{name} (253:1)" for name in self.maps)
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
            assert op == "dd" and "conv=fsync" in args
        return ""


@pytest.fixture
def env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[thin.DmThinPool, Kernel, Path, Mock]:
    k = Kernel()
    node = Mock()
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


def test_session(env: Env) -> None:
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
    vm.close()
    assert k.ids == {b} and vm.teardown_clean
