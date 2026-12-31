"""Cluster visualization dashboard: stdlib HTTP server, demo simulator, and static console."""

from swarmlab.dashboard.demo import ClusterSimulator
from swarmlab.dashboard.loss_curve import LossCurveCodec, LossCurveError
from swarmlab.dashboard.public_bundle import export_public_loss_curve, load_public_loss_curve
from swarmlab.dashboard.public_exhibit import (
    DvrCodec,
    DvrSource,
    PublicExhibitBundle,
    WitnessEvidence,
    build_public_exhibit,
    export_public_exhibit,
    load_public_exhibit,
)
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
    MissionCodec,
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
    "DvrCodec",
    "DvrSource",
    "LossCurveCodec",
    "LossCurveError",
    "MissionCodec",
    "ProxySource",
    "PublicExhibitBundle",
    "StaticExportError",
    "StaticExportLeakError",
    "StaticExportManifest",
    "StaticExportResult",
    "UpstreamError",
    "WitnessEvidence",
    "build_frontier_payload",
    "build_public_exhibit",
    "export_public_exhibit",
    "export_public_loss_curve",
    "export_static_frontier",
    "format_sse",
    "load_public_exhibit",
    "load_public_loss_curve",
    "resolve_static",
    "scan_export_for_leaks",
    "verify_static_bundle",
]
