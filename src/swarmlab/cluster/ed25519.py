"""Preserve module identity for callers that patch the legacy signing helpers."""

import sys
from typing import TYPE_CHECKING

from swarmlab.contracts import ed25519

if TYPE_CHECKING:
    from swarmlab.contracts.ed25519 import *  # noqa: F403

    _L = ed25519._L  # pyright: ignore[reportPrivateUsage]
    _expand_seed = ed25519._expand_seed  # pyright: ignore[reportPrivateUsage]
else:
    sys.modules[__name__] = ed25519
