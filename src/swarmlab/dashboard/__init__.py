"""Cluster visualization dashboard: stdlib HTTP server, demo simulator, and static console."""

from swarmlab.dashboard.demo import ClusterSimulator
from swarmlab.dashboard.server import (
    DEFAULT_HOST,
    DEFAULT_PORT,
    DashboardServer,
    DemoSource,
    ProxySource,
    UpstreamError,
    format_sse,
    resolve_static,
)

__all__ = [
    "DEFAULT_HOST",
    "DEFAULT_PORT",
    "ClusterSimulator",
    "DashboardServer",
    "DemoSource",
    "ProxySource",
    "UpstreamError",
    "format_sse",
    "resolve_static",
]
