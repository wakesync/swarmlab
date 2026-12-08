"""JSON Schema export for the core Layer-0 contract models.

This module is pure: no subprocesses, no network I/O, no filesystem access.
"""

from __future__ import annotations

from pydantic import BaseModel

from swarmlab.contracts.models import (
    Attempt,
    BoardTask,
    FrontierSnapshot,
    ProblemSpec,
    TrajectoryRecord,
    VerificationReceipt,
)

__all__ = ["CORE_CONTRACT_MODELS", "export_json_schemas"]

CORE_CONTRACT_MODELS: tuple[type[BaseModel], ...] = (
    ProblemSpec,
    Attempt,
    VerificationReceipt,
    TrajectoryRecord,
    FrontierSnapshot,
    BoardTask,
)


def export_json_schemas() -> dict[str, dict[str, object]]:
    """Return Pydantic JSON schemas keyed by model class name, sorted by name.

    Schemas describe the validation (input) form of each model.
    """
    schemas: dict[str, dict[str, object]] = {}
    for model in sorted(CORE_CONTRACT_MODELS, key=lambda m: m.__name__):
        schemas[model.__name__] = dict(model.model_json_schema(mode="validation"))
    return schemas
