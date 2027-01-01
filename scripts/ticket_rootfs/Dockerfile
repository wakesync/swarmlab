# Read-only Firecracker guest for SwarmLab ticket checks. Build it with
# scripts/build_swarmlab_ticket_rootfs.py, which records every input digest.
# Every download below is pinned by digest, lockfile hash or snapshot date.

FROM node:24-trixie-slim@sha256:fc3d17e5f2086c620cceb5410af6a7b1e44e6e3079865fbd991101784c896fe6 AS node
WORKDIR /opt/ticket-tools
COPY package.json package-lock.json ./
RUN npm ci --ignore-scripts --no-audit --no-fund && rm -f node_modules/.package-lock.json

FROM python:3.12-slim-trixie@sha256:d348349087e79cfc52b4a3eda389c62ff9cee8f71f01cafb9e0f4e3e7eb70c14 AS base
ENV SOURCE_DATE_EPOCH=1797552000 \
    DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONHASHSEED=0
# The dated archive never changes, so package versions cannot drift.
RUN rm -f /etc/apt/sources.list.d/* \
    && printf '%s\n' \
        'deb [check-valid-until=no] http://snapshot.debian.org/archive/debian/20261218T000000Z trixie main' \
        'deb [check-valid-until=no] http://snapshot.debian.org/archive/debian-security/20261218T000000Z trixie-security main' \
        > /etc/apt/sources.list \
    && printf 'Acquire::Retries "5";\n' > /etc/apt/apt.conf.d/80-retries

FROM base AS rootfs
RUN apt-get update -qq \
    && apt-get install -y -qq --no-install-recommends \
        e2fsprogs git iproute2 openssl procps ripgrep \
    && rm -rf /var/lib/apt/lists/*
RUN printf '%s\n' 'uv==0.10.10 --hash=sha256:e42e9e4a196ef75d1089715574eb1fe9bb62d390da05c6c8b36650a4de23d59f' > /tmp/uv.txt \
    && pip install --no-cache-dir --no-compile --disable-pip-version-check --root-user-action=ignore \
        --only-binary :all: --require-hashes -r /tmp/uv.txt \
    && rm /tmp/uv.txt

COPY --from=node /usr/local/bin/node /usr/local/bin/node
COPY --from=node /opt/ticket-tools /opt/ticket-tools
RUN ln -s /opt/ticket-tools/node_modules/.bin/quint /usr/local/bin/quint

# The project itself is not installed. A .pth file points at the checkout instead,
# so an image never carries SwarmLab source.
COPY pyproject.toml uv.lock /tmp/project/
RUN cd /tmp/project \
    && UV_PROJECT_ENVIRONMENT=/opt/swarmlab-venv uv sync --locked --no-install-project \
        --no-cache --link-mode copy --python /usr/local/bin/python3.12 --no-python-downloads \
    && echo /work/repo/src > /opt/swarmlab-venv/lib/python3.12/site-packages/swarmlab-checkout.pth \
    && rm -rf /tmp/project

RUN groupadd -g 1000 agent && useradd -m -u 1000 -g 1000 -s /bin/bash agent && mkdir -p /work
ADD --checksum=sha256:ce0502bdef65dc26c242a9e56379a9bb26de6f3db38f0e3989339d46a542f5eb \
    https://github.com/informalsystems/quint/releases/download/evaluator/v0.7.1/quint_evaluator-x86_64-unknown-linux-gnu.tar.gz \
    /tmp/evaluator.tar.gz
RUN cd ~agent \
    && mkdir -p .quint/rust-evaluator-v0.7.1 \
    && tar -xzf /tmp/evaluator.tar.gz --no-same-owner -C .quint/rust-evaluator-v0.7.1 \
    && rm /tmp/evaluator.tar.gz \
    && chown -R 1000:1000 .

COPY guest.env /etc/swarmlab-guest.env
RUN [ -e /usr/bin/python3 ] || ln -s /usr/local/bin/python3 /usr/bin/python3
COPY --chmod=0755 swarm-guest-init /sbin/swarm-guest-init
COPY --chmod=0755 swarm_vsock_agent.py /usr/local/bin/swarm-vsock-agent
COPY --chmod=0700 swarm_hibernation_helper.py /usr/local/sbin/swarm-hibernation-helper
COPY --chmod=0755 ticket_selfcheck.py /usr/local/bin/ticket-selfcheck

# Account tools stamp the build day into the third shadow field. Pin it to the epoch day.
RUN sed -i -E "s/^([^:]*:[^:]*):[^:]*/\1:$((SOURCE_DATE_EPOCH / 86400))/" /etc/shadow

# The root is mounted read-only, so bytecode must exist up front. Hash-based .pyc
# files stay valid after the timestamps are normalized.
RUN find /usr/local/lib/python3.12 /opt/swarmlab-venv -name __pycache__ -type d -prune -exec rm -rf {} + \
    && { python -m compileall -q -j 1 --invalidation-mode unchecked-hash \
        /usr/local/lib/python3.12 /opt/swarmlab-venv/lib/python3.12 > /dev/null || true; } \
    && rm -rf /var/log/* /var/cache/* /root/.cache /root/.npm /tmp/* /etc/passwd- /etc/shadow- /etc/group- /etc/gshadow- /etc/subuid- /etc/subgid-

FROM base AS imager
RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends e2fsprogs libarchive13t64
COPY --from=rootfs / /tree
# Sorted tar input plus fixed times, UUID and hash seed give identical images.
RUN set -eu; \
    printf '127.0.0.1 localhost\n::1 localhost\n' > /tree/etc/hosts; \
    printf 'swarmlab-ticket\n' > /tree/etc/hostname; \
    : > /tree/etc/resolv.conf; \
    rm -f /tree/.dockerenv; \
    mkdir /out; \
    tar --sort=name --mtime="@${SOURCE_DATE_EPOCH}" --numeric-owner --format=gnu \
        -C /tree -cf /tmp/rootfs.tar .; \
    mib=$(( $(stat -c %s /tmp/rootfs.tar) / 1048576 * 115 / 100 + 64 )); \
    inodes=$(( $(tar -tf /tmp/rootfs.tar | wc -l) + 1024 )); \
    E2FSPROGS_FAKE_TIME="${SOURCE_DATE_EPOCH}" mke2fs -q -t ext4 -b 4096 -m 0 -N "$inodes" \
        -O ^has_journal -U 5a1ab000-0000-4000-8000-000000000001 \
        -E hash_seed=5a1ab000-0000-4000-8000-000000000002,lazy_itable_init=0,nodiscard \
        -d /tmp/rootfs.tar /out/rootfs.ext4 "${mib}M"; \
    e2fsck -fn /out/rootfs.ext4; \
    dpkg-query --admindir=/tree/var/lib/dpkg -W > /out/debian-packages.txt

FROM scratch AS artifact
COPY --from=imager /out/ /
