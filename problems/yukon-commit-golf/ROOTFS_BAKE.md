# Offline Rootfs Bake Recipe: `yukon-commit-golf`

This checklist builds a deterministic, network-disabled read-only ext4 rootfs image for running `Layr-Labs/commit.golf` inside SwarmLab's jailed Firecracker Witness on `robot-swarm-1..4,6`.

**Cluster safety:** Never touch `robot-swarm-5`. Never run `yukon submit`, never open PRs against `Layr-Labs/commit.golf`, and never bake GitHub or Yukon tokens into the image.

## 1. Pinned Upstream Inputs (Verified 2026-12-24)

- Upstream repo: `https://github.com/Layr-Labs/commit.golf` (branch `master`)
- Pinned base SHA: `2cd59c35e476e9280d63cc929d7e83a7658b3592`
- Default high-headroom track: `commit-golf-64-32-pareto`
- Lean 4 toolchain (`lean-toolchain`): `leanprover/lean4:v4.35.0`
- `elan` installer pin: `464c9d28395000a2a0128e07081e4956d50eced2`
- `leanprover/comparator` pin: `e3dcf3083fc53d44b27a4431fabf7d43181583f5` (bundles matching `lean4export`)
- `Zouuup/landrun` pin: `811cfff51ceaf3d9843708aa6d22e9b84ccac8b4` (requires Go 1.24+ during bake only)
- Guest OS kernel/init prerequisites (matching `scripts/vm-setup.sh` and `verifier/verify.py`):
  - Ubuntu 26.04 base with `systemd >= 257` (`PrivatePIDs`)
  - Linux Landlock LSM enabled (`/sys/kernel/security/lsm` contains `landlock`, ABI `>= 8`). Measured: 6.1.102 has no Landlock (`ENOSYS`), 6.8 with ABI 4 makes `landrun` hang, 7.0 with ABI 8 works. The version name proves nothing, so the worker measures the ABI in the guest before each verification
  - Non-root judge user `golf` with home `/srv/golf` (note: `ProtectSystem=strict` excludes `/home`, so keep the judge home and repo under `/srv`)
  - Memory budget: >= 24 GiB guest RAM (upstream `verify.py` sets `MemoryMax=24 GiB`, `MemorySwapMax=0`, `CPUAffinity` pinned to 2 CPUs)

## 2. Offline Bake Steps (Run on Builder Host with Controlled Egress)

1. Provision base Ubuntu 26.04 rootfs with `git`, `curl`, `ca-certificates`, `python3` (>= 3.12), `gcc`, `make`, `zstd`, `kmod`, `systemd` (>= 257), and Go (>= 1.24, removable after building `landrun`).
2. Create the unprivileged judge user under `/srv/golf` and the writable overlay staging parent `/srv/commit-benchmark-stage` (must be outside `/tmp`, `/var/tmp`, `/dev/shm`, and `/home` because upstream `verifier/verify.py` enforces `PrivateTmp=yes`, `TemporaryFileSystem=/dev/shm`, and `ProtectSystem=strict`, and needs enough free disk space for a full staging copy of `/srv/commit-benchmark` including `.lake`):
   ```bash
   useradd --create-home --home-dir /srv/golf --shell /bin/bash golf
   install -d -o golf -g golf /srv/commit-benchmark /srv/commit-benchmark-stage
   ```
3. Clone `Layr-Labs/commit.golf` into `/srv/commit-benchmark` and check out the exact pinned SHA:
   ```bash
   git clone --filter=blob:none https://github.com/Layr-Labs/commit.golf /srv/commit-benchmark
   git -C /srv/commit-benchmark checkout --detach 2cd59c35e476e9280d63cc929d7e83a7658b3592
   test "$(git -C /srv/commit-benchmark rev-parse HEAD)" = "2cd59c35e476e9280d63cc929d7e83a7658b3592"
   ```
4. Copy SwarmLab's locked `problems/yukon-commit-golf/verify_wrapper.py` into `/srv/swarmlab-verifier/verify_wrapper.py` (mode `0555`, owned by `root:root`) and verify its SHA-256 matches `problems/yukon-commit-golf/lock.json`.
5. Run upstream setup once as `golf` (with `BENCHMARK_INSECURE_LOCAL` unset) to pre-bake `elan`, Lean `v4.35.0`, `comparator`, `lean4export`, `landrun`, Mathlib/VCVio/ArkLib `.lake` olean caches, and prebuilt `CommitGolf` + `CommitGolfTests`:
   ```bash
   sudo -u golf env -i HOME=/srv/golf PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
     bash -lc 'cd /srv/commit-benchmark && bash scripts/setup.sh'
   ```
6. Strip bake-only credentials, shell history, Go caches, and temporary `.work/` directories; keep `/srv/golf/.elan`, `/srv/commit-benchmark/.lake`, and `/srv/commit-benchmark/verifier/.tools` intact.
7. Install the SwarmLab guest runtime from this checkout. The files are shared with the ticket guest, except for the environment. `check_commit_golf_rootfs.py` compares their content:
   ```bash
   install -D -o root -g root -m 0755 scripts/ticket_rootfs/swarm-guest-init <rootfs>/usr/sbin/swarm-guest-init
   install -D -o root -g root -m 0755 scripts/ticket_rootfs/swarm_vsock_agent.py <rootfs>/usr/local/bin/swarm-vsock-agent
   install -D -o root -g root -m 0644 scripts/commit_golf_rootfs/guest.env <rootfs>/etc/swarmlab-guest.env
   install -d -o root -g root -m 0755 <rootfs>/work
   ```
   If the guest kernel has vsock as a module (Ubuntu kernels do), the image also needs `kmod` and the modules in `/usr/lib/modules/<release>`, where `<release>` equals the name inside the kernel file (`Linux version ...`). Copy them from an unpacked `linux-modules` package, never unpack it onto `<rootfs>` because `/lib` is a symlink there, then run `depmod -b <rootfs> <release>`: the package has no `modules.dep`. `docs/playbooks/commit-golf-witness.md` has the commands. At boot the init mounts the stage disk, a tmpfs on `/var/lib/systemd` and `securityfs`, then starts systemd with the agent as a service. None of this writes to the image.
8. Seal into a read-only ext4 image (`commit-golf-v1.ext4`) and record its SHA-256 alongside `problems/yukon-commit-golf/lock.json`. At Firecracker guest boot, mount a writable volume (with enough disk space for a full `.lake` copy) at `/srv/commit-benchmark-stage` owned by `golf:golf`.

## 3. Offline Preflight & Determinism Verification Checklist

Run inside a Firecracker guest booted from `commit-golf-v1.ext4` with NO network interface (`--network=none`):

- [ ] `systemctl --version` reports `>= 257` and `/sys/kernel/security/lsm` includes `landlock`, with ABI `>= 8`.
- [ ] `python3 -c 'import sys; from pathlib import Path; sys.path.insert(0, "verifier"); from verify import linux_preflight, tools_env; linux_preflight(tools_env(Path(".").resolve()))'` exits `0` as user `golf`.
- [ ] `git rev-parse HEAD` equals `2cd59c35e476e9280d63cc929d7e83a7658b3592` and `git status --porcelain` is clean.
- [ ] Running the locked wrapper on baseline `commit-golf-64-32-pareto` directly against `/srv/commit-benchmark`:
  ```bash
  python3 -I -B /srv/swarmlab-verifier/verify_wrapper.py \
    --repo /srv/commit-benchmark \
    --track commit-golf-64-32-pareto \
    --expected-commit 2cd59c35e476e9280d63cc929d7e83a7658b3592
  ```
  and in Witness blob-workdir overlay mode (where `.` has no `.git`, `.lake`, or `verifier/.tools`, overlaying only `submission-commit-golf-64-32-pareto` onto a fresh writable staging copy under `/srv/commit-benchmark-stage` without mutating `/srv/commit-benchmark`):
  ```bash
  python3 -I -B /srv/swarmlab-verifier/verify_wrapper.py \
    --repo . \
    --baked-repo /srv/commit-benchmark \
    --stage-root /srv/commit-benchmark-stage \
    --track commit-golf-64-32-pareto \
    --expected-commit 2cd59c35e476e9280d63cc929d7e83a7658b3592 \
    --timeout-seconds 14640
  ```
  emits a single JSON line with `"ok": true`, `"direction": "minimize"`, `"score": 405449900236800.0`, `"prover_cycles": 3959471682`, `"proof_bytes": 102400`, `"binding_security_bits": 120`, `"hiding_security_bits": 120`.
- [ ] Second replicate produces bit-for-bit identical canonical JSON (`min_witness_replicates=1` or `2` parity check).
- [ ] Verify network isolation: `curl` / socket connect fails immediately with network unreachable.
- [ ] Confirm zero secrets exist in `/srv/golf`, `/etc`, or environment variables (`GITHUB_TOKEN`, `GH_TOKEN`, `YUKON_TOKEN` absent).
