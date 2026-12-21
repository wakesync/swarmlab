"""Dependency-free wire protocol constants for Liquid Fuzzer report delivery."""

from __future__ import annotations

REPORT_FD_ENV = "_SWARMLAB_FUZZ_REPORT_FD"
SEED_ENV = "SWARMLAB_FUZZ_SEED"
MAX_REPORT_BYTES = 4 * 1024 * 1024
REPORT_SCHEMA_VERSION = 1
