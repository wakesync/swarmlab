"""Cluster visualization dashboard: stdlib HTTP server, demo simulator, and static console."""

from swarmlab.dashboard.demo import ClusterSimulator
from swarmlab.dashboard.loss_curve import LossCurveCodec, LossCurveError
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
from swarmlab.dashboard.static_export import (
    StaticExportError,
    StaticExportLeakError,
    StaticExportManifest,
    StaticExportResult,
    build_frontier_payload,
    export_static_frontier,
    scan_export_for_leaks,
    verify_static_bundle,
)

__all__ = [
    "DEFAULT_HOST",
    "DEFAULT_PORT",
    "ClusterSimulator",
    "DashboardServer",
    "DemoSource",
    "LossCurveCodec",
    "LossCurveError",
    "ProxySource",
    "StaticExportError",
    "StaticExportLeakError",
    "StaticExportManifest",
    "StaticExportResult",
    "UpstreamError",
    "build_frontier_payload",
    "export_static_frontier",
    "format_sse",
    "resolve_static",
    "scan_export_for_leaks",
    "verify_static_bundle",
]
