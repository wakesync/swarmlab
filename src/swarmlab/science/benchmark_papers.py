"""Ready-to-run specs for the registered papers. Thresholds are fixture hypotheses, not quotes."""

from swarmlab.science.paper_claim_verifier import (
    REGISTRY,
    ClaimCheckSpec,
    PaperClaim,
    PaperSpec,
)


def benchmark_papers() -> tuple[PaperSpec, ...]:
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
