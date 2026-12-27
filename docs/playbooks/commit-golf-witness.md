# Boot the commit.golf Witness

Runbook for a KVM host. The offline tests use a fake VM. Only the steps below show that the guest boots, that vsock answers, which Landlock ABI the guest has and that the score is right.

Run everything as root from the repository root, with the project environment active (`uv sync`). Replace the paths with those of the host. `STATE` must be on a disk, not on a tmpfs: the worker keeps its own copy of the image there.

```bash
OLD=/srv/persist/rootfs/commit-golf-v1.ext4
IMAGE=/srv/persist/rootfs/commit-golf-v2.ext4
KERNEL=/srv/persist/kernels/vmlinux-7.0.0-56-generic
STATE=/srv/persist/commit-golf-worker
BASE=2cd59c35e476e9280d63cc929d7e83a7658b3592
mkdir -p "$STATE"
```

## 1. Choose the kernel

Firecracker needs an uncompressed `vmlinux`. Use the file that booted the manual replays, with the SHA-256 recorded at that time. Do not compute the expected value from the file now, because that would check nothing.

```bash
KSHA=9ed984b2913e7203479845d7dc26126d66c995306684ed26655386bd1df7e2f2
echo "$KSHA  $KERNEL" | sha256sum -c -
chown root:root "$KERNEL" && chmod 0644 "$KERNEL"
```

Expected: `OK`. Stop here if it says `FAILED`.

Only if there is no such file, extract one. `VMLINUZ` is a file in `/boot`, or `boot/vmlinuz-<release>` in a directory where you unpacked the `linux-image` package with `dpkg-deb -x`. The script `extract-vmlinux` is in the kernel source and in the `linux-headers` package under `scripts/`. This records a new digest, so keep it for all later runs.

```bash
VMLINUZ=/boot/vmlinuz-7.0.0-56-generic
mkdir -p "$(dirname "$KERNEL")"
extract-vmlinux "$VMLINUZ" > "$KERNEL"
chmod 0644 "$KERNEL"
KSHA=$(sha256sum "$KERNEL" | cut -d' ' -f1); echo "$KSHA"
```

In both cases, read the release name from the kernel file. The modules in step 2 must have exactly this name:

```bash
REL=$(grep -aoE 'Linux version [0-9][^ ]*' "$KERNEL" | head -n 1 | cut -d' ' -f3); echo "$REL"
```

## 2. Add the guest runtime to a copy of the image

Lean and the caches stay as they are, so no full bake is needed. The original image is not changed.

In Ubuntu kernels vsock is a module, so the image needs the modules of this kernel. `MODULES` is the directory that contains `$REL`. If the host has them, use `MODULES=/lib/modules`. Otherwise unpack the `linux-modules` package into a scratch directory. Never unpack it onto the mounted image: `/lib` is a symlink there.

```bash
MODULES_DEB=/path/to/linux-modules-7.0.0-56-generic.deb
UNPACKED=$(mktemp -d)
dpkg-deb -x "$MODULES_DEB" "$UNPACKED"
# Packages use one of these two layouts.
for dir in "$UNPACKED/lib/modules" "$UNPACKED/usr/lib/modules"; do
  if [ -d "$dir/$REL" ]; then MODULES=$dir; fi
done
```

Check the name before the copy. If this fails, the modules belong to another kernel:

```bash
ls -d "$MODULES/$REL/kernel/net/vmw_vsock"
```

Copy the image and mount the copy. Continue only if the mount worked:

```bash
cp --sparse=always "$OLD" "$IMAGE"
mkdir -p /mnt/golf && mount -o loop "$IMAGE" /mnt/golf && mountpoint /mnt/golf
```

```bash
install -D -o root -g root -m 0755 scripts/ticket_rootfs/swarm-guest-init /mnt/golf/usr/sbin/swarm-guest-init
install -D -o root -g root -m 0755 scripts/ticket_rootfs/swarm_vsock_agent.py /mnt/golf/usr/local/bin/swarm-vsock-agent
install -D -o root -g root -m 0644 scripts/commit_golf_rootfs/guest.env /mnt/golf/etc/swarmlab-guest.env
install -d -o root -g root -m 0755 /mnt/golf/work
ls -l /mnt/golf/usr/sbin/modprobe
```

`modprobe` must exist in the image (package `kmod`). Then add the modules. A package has no `modules.dep`, so `depmod` must create it:

```bash
mkdir -p /mnt/golf/usr/lib/modules
cp -a "$MODULES/$REL" /mnt/golf/usr/lib/modules/
depmod -b /mnt/golf "$REL"
modprobe -d /mnt/golf -S "$REL" --show-depends vmw_vsock_virtio_transport
```

The last command loads nothing. Expected: three `insmod` lines, for `vsock`, `vmw_vsock_virtio_transport_common` and `vmw_vsock_virtio_transport`.

```bash
umount /mnt/golf
chmod 0644 "$IMAGE"
if [ -n "${UNPACKED:-}" ]; then rm -rf "$UNPACKED"; fi
```

The baked checkout in `commit-golf-v1.ext4` is 8149 MiB, so the 32768 MiB stage disk is large enough. For another image, run `du -sm --exclude=.work /mnt/golf/srv/commit-benchmark` before the unmount. If the result leaves too little room for the build, raise `--stage-mib` in step 4 (at most 65536).

## 3. Check the host

```bash
python3 -B scripts/check_commit_golf_host.py --rootfs "$IMAGE" --kernel "$KERNEL" \
  --kernel-sha256 "$KSHA" --ramdisk "$STATE"
```

This changes nothing. Expected: exit code 0 and `"ready": true`.

## 4. Start the stock worker

`witness_worker_command` in the plan has the options for the Witness, including the path policy of the track:

```bash
python3 -B scripts/run_commit_golf_swarm.py --dry-run-plan --rootfs "$IMAGE" \
  --kernel "$KERNEL" --kernel-sha256 "$KSHA" > /tmp/golf-plan.json
git clone --mirror https://github.com/Layr-Labs/commit.golf /srv/persist/repos/commit.golf.git
export SWARMLAB_WORKER_TOKEN=$(openssl rand -hex 32)
mapfile -t WORKER < <(python3 -c 'import json; print(*json.load(open("/tmp/golf-plan.json"))["witness_worker_command"], sep="\n")')
"${WORKER[@]}" --ramdisk "$STATE" --port 18911 &
```

One host runs one worker per cgroup, so stop the regular worker first. A wrong digest, a symlink or a missing kernel file ends the start with a message.

## 5. Replay the baseline twice

```bash
python3 - "$BASE" > /tmp/golf-request.json <<'PY'
import json, shlex, sys
plan = json.load(open("/tmp/golf-plan.json"))
print(json.dumps({
    "repo_path": "/srv/persist/repos/commit.golf.git", "base_sha": sys.argv[1],
    "verify_cmd": shlex.join(plan["verifier_command"]), "timeout_s": 14940,
    "vcpus": 2, "mem_mib": 24576, "work_mib": 4096,
}))
PY
for run in 1 2; do
  curl -sS --max-time 16000 -H "X-Swarmlab-Worker-Token: $SWARMLAB_WORKER_TOKEN" \
    --data-binary @/tmp/golf-request.json http://127.0.0.1:18911/v1/verify > "/tmp/golf-$run.json"
done
python3 - <<'PY'
import hashlib, json
runs = [json.load(open(f"/tmp/golf-{n}.json")) for n in (1, 2)]
for run in runs:
    if "error" in run:
        raise SystemExit(run["error"])
    receipt = run["runner_receipt"]
    print(receipt["exit_code"], run["security_acceptance"], run["environment_digest"][:16],
          json.loads(receipt["stdout"])["score"],
          hashlib.sha256(receipt["stdout"].encode()).hexdigest()[:10])
print("identical:", runs[0]["runner_receipt"]["stdout"] == runs[1]["runner_receipt"]["stdout"])
PY
```

Expected: two lines that start with `0 True`, have the same environment digest, the score `405449900236800.0` and the output digest `c925963bb3`, then `identical: True`. The manual replays took about 1230 seconds each. The first request also copies the image.

Stop the worker with `kill %1`.

## If it fails

| Reply | Meaning |
| --- | --- |
| `commit.golf needs a worker with --jailed-verify and --stage-mib` | The request reached a worker that was not started as in step 4 |
| `commit.golf preflight: guest Landlock ABI must be >= 8, measured ...` | Wrong guest kernel |
| `commit.golf preflight: /sys/kernel/security/lsm ... does not list landlock` | Landlock is not in the kernel's LSM list, or `securityfs` is not mounted |
| `worker operation failed`, log says `vsock guest unavailable` | The guest did not boot, or it has no vsock module for this kernel. The init writes `no vsock: ...` to the guest console, but the worker discards that console. Check the image with step 3 and the `modprobe --show-depends` command of step 2 |
| `worker operation failed`, log says `guest kernel is a symlink or differs from the expected SHA-256` | The kernel file was replaced after the start |
| `insufficient ramdisk space` | `STATE` is too small for the image copy and the stage disk |

As a control, start the worker without `--kernel` and `--kernel-sha256`. It then uses `$STATE/vmlinux-6.1.102`, which a new `STATE` directory does not have. First copy that file there from the `--ramdisk` directory of the regular worker (default `/mnt/ramdisk/openswarm`), otherwise the control fails for the wrong reason. The 6.1.102 kernel must be refused at the preflight within about a minute after the image copy, not after a long verification.
