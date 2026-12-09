"""Layer 1B: model-agnostic research harness, trajectories, and task board."""

from swarmlab.harness.arena import (
    ArenaBenchmarkReport,
    ArenaConfig,
    ArenaMode,
    ArenaParticipant,
    ArenaRunner,
    BenchmarkTaskEntry,
    FamilyBenchmarkStats,
    PostHocAuditFn,
    Risk1AuditStatus,
    Risk1AuditSummary,
    TaskBenchmarkResult,
    render_benchmark_markdown,
)
from swarmlab.harness.board import TaskBoard, TaskBoardError
from swarmlab.harness.loop import IterationOutcome, RepairEpisodeOutcome, ResearchLoop, VerifierFn
from swarmlab.harness.model_adapter import (
    ExternalCommandAdapter,
    ModelAdapter,
    ModelAdapterError,
    ModelProposal,
    OpenAICompatibleAdapter,
    ScriptedAdapter,
    build_research_prompt,
    parse_proposal_json,
)
from swarmlab.harness.scrub import scrub_text, scrub_trajectory
from swarmlab.harness.trajectories import (
    TrajectoryExporter,
    TrajectoryStore,
    build_trajectory,
    compute_reward_scalar,
    prompt_sha256,
)

__all__ = [
    "ArenaBenchmarkReport",
    "ArenaConfig",
    "ArenaMode",
    "ArenaParticipant",
    "ArenaRunner",
    "BenchmarkTaskEntry",
    "ExternalCommandAdapter",
    "FamilyBenchmarkStats",
    "IterationOutcome",
    "ModelAdapter",
    "ModelAdapterError",
    "ModelProposal",
    "OpenAICompatibleAdapter",
    "PostHocAuditFn",
    "RepairEpisodeOutcome",
    "ResearchLoop",
    "Risk1AuditStatus",
    "Risk1AuditSummary",
    "ScriptedAdapter",
    "TaskBenchmarkResult",
    "TaskBoard",
    "TaskBoardError",
    "TrajectoryExporter",
    "TrajectoryStore",
    "VerifierFn",
    "build_research_prompt",
    "build_trajectory",
    "compute_reward_scalar",
    "parse_proposal_json",
    "prompt_sha256",
    "render_benchmark_markdown",
    "scrub_text",
    "scrub_trajectory",
]
