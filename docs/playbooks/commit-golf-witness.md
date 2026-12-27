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

In Ubuntu kernels vsock is a module, so the image needs the modules of this kernel. `MODULES` is the directory that contains `$REL`. Start with the host modules:

```bash
UNPACKED=
MODULES=/lib/modules
```

If the host lacks this release, unpack the `linux-modules` package into a scratch directory. Never unpack it onto the mounted image: `/lib` is a symlink there.

```bash
MODULES_DEB=/path/to/linux-modules-7.0.0-56-generic.deb
MODULES=
UNPACKED=$(mktemp -d)
dpkg-deb -x "$MODULES_DEB" "$UNPACKED"
# Packages use one of these two layouts.
for dir in "$UNPACKED/lib/modules" "$UNPACKED/usr/lib/modules"; do
  if [ -d "$dir/$REL" ]; then MODULES=$dir; fi
done
```

Check the name before the copy. If this fails, the modules belong to another kernel:

```bash
test -n "$MODULES" && ls -d "$MODULES/$REL/kernel/net/vmw_vsock"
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
chroot /mnt/golf /usr/sbin/modprobe --version
```

If `modprobe` is missing, install `kmod` on the mounted **copy** using one of the two methods below. The guest itself never has a network.

**Build host with network (tested on the first image).** The Ubuntu 26.04.1 (`resolute`) image lacked both `kmod` and `libkmod2`. Installing `kmod` with apt pulled in `libkmod2`; both were `34.2-2ubuntu2` in that run, not required versions. `/usr/sbin/modprobe` then linked to `../bin/kmod`.

Use a private mount namespace so even an interrupted build cannot leave new bind mounts on the host. Check that the loop device backs the copy and the bind targets are free. Move the image's resolver file aside, including a dangling symlink, rather than copying through it:

```bash
unshare --mount --propagation private bash -s -- "$IMAGE" <<'BUILD'
(
  set -eu
  root=/mnt/golf
  mountpoint -q "$root"
  device=$(findmnt -n -o SOURCE --mountpoint "$root")
  losetup -l -j "$1" -n -O NAME | grep -Fx -- "$device"
  for dir in proc sys dev; do
    test -d "$root/$dir" && test ! -L "$root/$dir" || exit 1
    if mountpoint -q "$root/$dir"; then exit 1; fi
  done
  resolver=$root/etc/resolv.conf
  saved=$(mktemp -d "$root/etc/resolver.XXXXXXXX")
  cleanup() {
    rc=$?
    for dir in dev sys proc; do
      if mountpoint -q "$root/$dir"; then umount "$root/$dir" || rc=1; fi
    done
    if [ -e "$saved/original" ] || [ -L "$saved/original" ]; then
      mv -Tf -- "$saved/original" "$resolver" || rc=1
    elif [ -f "$saved/absent" ]; then
      rm -f -- "$resolver" "$saved/absent" || rc=1
    fi
    rmdir "$saved" || rc=1
    exit "$rc"
  }
  trap cleanup EXIT
  if [ -e "$resolver" ] || [ -L "$resolver" ]; then
    mv -T -- "$resolver" "$saved/original"
  else
    touch "$saved/absent"
  fi
  cp -L --remove-destination /etc/resolv.conf "$resolver"
  for dir in proc sys dev; do mount --bind "/$dir" "$root/$dir"; done
  chroot "$root" /bin/sh -ec '
    export DEBIAN_FRONTEND=noninteractive
    apt-get update -qq
    apt-get install -y --no-install-recommends kmod
    apt-get clean
  '
)
BUILD
```

Stop on error. Only after the binds are gone and the resolver is restored, clean the package lists and verify the installation:

```bash
chroot /mnt/golf /bin/sh -ec 'rm -rf /var/lib/apt/lists/*; /usr/sbin/modprobe --version'
```

**Offline alternative (not tried on the image).** Check the release, architecture and installed packages first:

```bash
cat /mnt/golf/etc/os-release
chroot /mnt/golf dpkg --print-architecture
chroot /mnt/golf dpkg-query -W
```

On a separate builder, download `libkmod2_*.deb`, `kmod_*.deb` and all other missing dependencies from the signed Ubuntu repositories for that release and architecture, matching the versions installed in the image. Put only those `.deb` files in `DEBS` on the host. The guest never has a network. Do not extract the packages onto the mount. Use the image's `dpkg` so `/var/lib/dpkg/status` records the installation:

```bash
(
  set -eu
  DEBS=/path/to/kmod-bundle
  bundle=$(mktemp -d /mnt/golf/var/tmp/kmod.XXXXXXXX)
  trap 'rm -rf -- "$bundle"' EXIT
  cp "$DEBS"/*.deb "$bundle/"
  unshare --net chroot /mnt/golf /bin/sh -ec 'dpkg -i "$1"/*.deb' sh "${bundle#/mnt/golf}"
  chroot /mnt/golf dpkg --audit
  chroot /mnt/golf /usr/sbin/modprobe --version
)
```

Stop on any error or audit output. Before unmounting, check that the temporary bundle and its `.deb` files are gone, even after an interrupted install. No host filesystems need to be bound into the copy.

Then add the modules. A package has no `modules.dep`, so `depmod` must create it:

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

Expected: two lines that start with `0 True`, have the same environment digest, the score `405449900236800.0` and the output digest `c925963bb3`, then `identical: True`. The manual replays took about 1230 seconds each. On an 80 GB image, allow about ten extra minutes on the first request for hashing and copying before the guest boots.

Stop the worker with `kill %1`.

## If it fails

| Reply | Meaning |
| --- | --- |
| `commit.golf needs a worker with --jailed-verify and --stage-mib` | The request reached a worker that was not started as in step 4 |
| `commit.golf preflight: guest Landlock ABI must be >= 8, measured ...` | Wrong guest kernel |
| `commit.golf preflight: /sys/kernel/security/lsm ... does not list landlock` | Landlock is not in the kernel's LSM list, or `securityfs` is not mounted |
| `commit.golf preflight: systemd user manager ...` | The judge user could not run a transient unit with `PrivatePIDs=yes`. A slow probe usually reports `exit code 124` (the guest agent ends it) rather than `timed out` (host limit). Check `user@1000.service`, `XDG_RUNTIME_DIR=/run/user/1000` and systemd >= 257 in the guest |
| `worker operation failed`, log says `vsock guest unavailable` | The guest did not boot, or it has no vsock module for this kernel. The init writes `no vsock: ...` to the guest console, but the worker discards that console. Check the image with step 3 and the `modprobe --show-depends` command of step 2 |
| `worker operation failed`, log says `guest kernel is a symlink or differs from the expected SHA-256` | The kernel file was replaced after the start |
| `insufficient ramdisk space` | `STATE` is too small for the image copy and the stage disk |

As a control, start the worker without `--kernel` and `--kernel-sha256`. It then uses `$STATE/vmlinux-6.1.102`, which a new `STATE` directory does not have. First copy that file there from the `--ramdisk` directory of the regular worker (default `/mnt/ramdisk/openswarm`), otherwise the control fails for the wrong reason. The 6.1.102 kernel must be refused at the preflight within about a minute after the image copy, not after a long verification.
