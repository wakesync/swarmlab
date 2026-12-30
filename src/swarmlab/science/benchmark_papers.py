"""Ready-to-run specs for the registered papers. Thresholds are fixture hypotheses, not quotes."""

from swarmlab.science.paper_claim_verifier import (
    REGISTRY,
    ClaimCheckSpec,
    PaperClaim,
    PaperSpec,
)


def benchmark_papers() -> tuple[PaperSpec, ...]:
    # The worker supports exactly three registered algorithms.
    if not 1 <= len(REGISTRY) <= 3 or len({p.benchmark_id for p in REGISTRY}) != len(REGISTRY):
        raise ValueError("invalid paper registry")
    return tuple(
        PaperSpec(
            benchmark_id=entry.benchmark_id,
            title=entry.title,
            doi=entry.doi,
            claims=(
                PaperClaim(
                    claim_id=entry.metric,
                    check=ClaimCheckSpec(
                        metric=entry.metric,
                        minimum_saving=entry.minimum_saving,
                        direction=entry.direction,
                    ),
                ),
            ),
        )
        for entry in REGISTRY
    )
