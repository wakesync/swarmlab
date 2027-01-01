# Read-only Firecracker guest for SwarmLab formal verification tasks
# (dafny-repair-mini and lean4-proof-mini). Build with
# scripts/build_formal_rootfs.py, which records every input and toolchain digest.
# Every download below is pinned by digest, lockfile hash or snapshot date.

ARG SOURCE_STAGE=fetch

FROM python:3.12-slim-trixie@sha256:d348349087e79cfc52b4a3eda389c62ff9cee8f71f01cafb9e0f4e3e7eb70c14 AS base
ENV SOURCE_DATE_EPOCH=1797552000 \
    DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONHASHSEED=0
# Dated archive ensures Debian package versions cannot drift across builds.
RUN rm -f /etc/apt/sources.list.d/* \
    && printf '%s\n' \
        'deb [check-valid-until=no] http://snapshot.debian.org/archive/debian/20261218T000000Z trixie main' \
        'deb [check-valid-until=no] http://snapshot.debian.org/archive/debian-security/20261218T000000Z trixie-security main' \
        > /etc/apt/sources.list \
    && printf 'Acquire::Retries "5";\n' > /etc/apt/apt.conf.d/80-retries

FROM base AS source-fetch
RUN apt-get update -qq \
    && apt-get install -y -qq --no-install-recommends unzip zstd \
    && rm -rf /var/lib/apt/lists/*
ADD --checksum=sha256:a46a9ff7cdd720f7955854c78e95df13f4cfe6b80691b05f8654fe19e8267179 \
    https://github.com/dafny-lang/dafny/releases/download/v4.11.0/dafny-4.11.0-x64-ubuntu-22.04.zip \
    /tmp/dafny.zip
ADD --checksum=sha256:55e2cc2afd82be700c651dbc0f39602b71563d160c9d9a04f05a23488ea0b44d \
    https://github.com/Z3Prover/z3/releases/download/z3-4.12.6/z3-4.12.6-x64-glibc-2.31.zip \
    /tmp/z3.zip
ADD --checksum=sha256:320f18e7d58271d95fced740522b5a5ed41b85b2af5bf0e8ab9a8dbc380e450a \
    https://github.com/leanprover/lean4/releases/download/v4.14.0/lean-4.14.0-linux.tar.zst \
    /tmp/lean4.tar.zst
RUN set -eu; \
    mkdir -p /opt/formal/dafny /opt/formal/z3 /opt/formal/lean4; \
    unzip -q /tmp/dafny.zip -d /tmp/dafny-extract; \
    cp -a /tmp/dafny-extract/dafny/. /opt/formal/dafny/; \
    chmod 0755 /opt/formal/dafny/dafny; \
    unzip -q /tmp/z3.zip -d /tmp/z3-extract; \
    cp -a /tmp/z3-extract/z3-4.12.6-x64-glibc-2.31/. /opt/formal/z3/; \
    chmod 0755 /opt/formal/z3/bin/z3; \
    tar --zstd -xf /tmp/lean4.tar.zst --no-same-owner --strip-components=1 -C /opt/formal/lean4; \
    chmod 0755 /opt/formal/lean4/bin/lean /opt/formal/lean4/bin/lake; \
    rm -rf /tmp/dafny.zip /tmp/dafny-extract /tmp/z3.zip /tmp/z3-extract /tmp/lean4.tar.zst

FROM base AS source-staged
RUN apt-get update -qq \
    && apt-get install -y -qq --no-install-recommends unzip zstd \
    && rm -rf /var/lib/apt/lists/*
COPY staged /tmp/staged
RUN set -eu; \
    mkdir -p /opt/formal/dafny /opt/formal/z3 /opt/formal/lean4; \
    if [ -f /tmp/staged/dafny.zip ]; then \
        unzip -q /tmp/staged/dafny.zip -d /tmp/dafny-extract; \
        cp -a /tmp/dafny-extract/dafny/. /opt/formal/dafny/; \
    else \
        tar -xf /tmp/staged/dafny.tar --no-same-owner -C /opt/formal/dafny; \
    fi; \
    chmod 0755 /opt/formal/dafny/dafny; \
    if [ -f /tmp/staged/z3.zip ]; then \
        unzip -q /tmp/staged/z3.zip -d /tmp/z3-extract; \
        cp -a /tmp/z3-extract/z3-4.12.6-x64-glibc-2.31/. /opt/formal/z3/; \
    else \
        tar -xf /tmp/staged/z3.tar --no-same-owner -C /opt/formal/z3; \
    fi; \
    chmod 0755 /opt/formal/z3/bin/z3; \
    if [ -f /tmp/staged/lean4.tar.zst ]; then \
        tar --zstd -xf /tmp/staged/lean4.tar.zst --no-same-owner --strip-components=1 -C /opt/formal/lean4; \
    else \
        tar -xf /tmp/staged/lean4.tar --no-same-owner -C /opt/formal/lean4; \
    fi; \
    chmod 0755 /opt/formal/lean4/bin/lean /opt/formal/lean4/bin/lake; \
    rm -rf /tmp/staged /tmp/dafny-extract /tmp/z3-extract

FROM source-${SOURCE_STAGE} AS toolchains

FROM base AS rootfs
RUN apt-get update -qq \
    && apt-get install -y -qq --no-install-recommends \
        e2fsprogs git iproute2 libgmp10 libicu76 libstdc++6 openssl procps ripgrep \
    && rm -rf /var/lib/apt/lists/*
RUN printf '%s\n' 'uv==0.10.10 --hash=sha256:e42e9e4a196ef75d1089715574eb1fe9bb62d390da05c6c8b36650a4de23d59f' > /tmp/uv.txt \
    && pip install --no-cache-dir --no-compile --disable-pip-version-check --root-user-action=ignore \
        --only-binary :all: --require-hashes -r /tmp/uv.txt \
    && rm /tmp/uv.txt

# Locked Python runtime; project source is never baked into the image.
COPY pyproject.toml uv.lock /tmp/project/
RUN cd /tmp/project \
    && UV_PROJECT_ENVIRONMENT=/opt/swarmlab-venv uv sync --locked --no-install-project \
        --no-cache --link-mode copy --python /usr/local/bin/python3.12 --no-python-downloads \
    && echo /work/repo/src > /opt/swarmlab-venv/lib/python3.12/site-packages/swarmlab-checkout.pth \
    && rm -rf /tmp/project

COPY --from=toolchains /opt/formal /opt/formal
RUN ln -s /opt/formal/dafny/dafny /usr/local/bin/dafny \
    && ln -s /opt/formal/z3/bin/z3 /usr/local/bin/z3 \
    && ln -s /opt/formal/lean4/bin/lean /usr/local/bin/lean \
    && ln -s /opt/formal/lean4/bin/lake /usr/local/bin/lake

RUN groupadd -g 1000 agent && useradd -m -u 1000 -g 1000 -s /bin/bash agent && mkdir -p /work \
    && cd ~agent && mkdir -p .elan/bin \
    && ln -s /opt/formal/lean4/bin/lean .elan/bin/lean \
    && ln -s /opt/formal/lean4/bin/lake .elan/bin/lake \
    && chown -R 1000:1000 .

COPY guest.env /etc/swarmlab-guest.env
RUN [ -e /usr/bin/python3 ] || ln -s /usr/local/bin/python3 /usr/bin/python3
COPY toolchain_lock.json /etc/swarmlab-formal-toolchain.json
COPY --chmod=0755 swarm-guest-init /sbin/swarm-guest-init
COPY --chmod=0755 swarm_vsock_agent.py /usr/local/bin/swarm-vsock-agent
COPY --chmod=0755 formal_selfcheck.py /usr/local/bin/formal-selfcheck

RUN --network=none setpriv --reuid=1000 --regid=1000 --init-groups env -i $(cat /etc/swarmlab-guest.env) formal-selfcheck --allow-host

# Pin /etc/shadow day field to SOURCE_DATE_EPOCH for reproducible images.
RUN sed -i -E "s/^([^:]*:[^:]*):[^:]*/\1:$((SOURCE_DATE_EPOCH / 86400))/" /etc/shadow

# Precompile hash-based .pyc files because / is mounted read-only at runtime.
RUN find /usr/local/lib/python3.12 /opt/swarmlab-venv -name __pycache__ -type d -prune -exec rm -rf {} + \
    && { python -m compileall -q -j 1 --invalidation-mode unchecked-hash \
        /usr/local/lib/python3.12 /opt/swarmlab-venv/lib/python3.12 > /dev/null || true; } \
    && rm -rf /var/log/* /var/cache/* /root/.cache /tmp/* /etc/passwd- /etc/shadow- /etc/group- /etc/gshadow- /etc/subuid- /etc/subgid-

FROM base AS imager
RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends e2fsprogs libarchive13t64
COPY --from=rootfs / /tree
RUN set -eu; \
    printf '127.0.0.1 localhost\n::1 localhost\n' > /tree/etc/hosts; \
    printf 'swarmlab-formal\n' > /tree/etc/hostname; \
    : > /tree/etc/resolv.conf; \
    rm -f /tree/.dockerenv; \
    mkdir /out; \
    tar --sort=name --mtime="@${SOURCE_DATE_EPOCH}" --numeric-owner --format=gnu \
        -C /tree -cf /tmp/rootfs.tar .; \
    mib=$(( $(stat -c %s /tmp/rootfs.tar) / 1048576 * 120 / 100 + 128 )); \
    inodes=$(( $(tar -tf /tmp/rootfs.tar | wc -l) + 2048 )); \
    E2FSPROGS_FAKE_TIME="${SOURCE_DATE_EPOCH}" mke2fs -q -t ext4 -b 4096 -m 0 -N "$inodes" \
        -O ^has_journal -U 5a1ab000-0000-4000-8000-000000000101 \
        -E hash_seed=5a1ab000-0000-4000-8000-000000000102,lazy_itable_init=0,nodiscard \
        -d /tmp/rootfs.tar /out/swarmlab-formal-rootfs-v1.ext4 "${mib}M"; \
    e2fsck -fn /out/swarmlab-formal-rootfs-v1.ext4; \
    dpkg-query --admindir=/tree/var/lib/dpkg -W > /out/debian-packages.txt

FROM scratch AS artifact
COPY --from=imager /out/ /
