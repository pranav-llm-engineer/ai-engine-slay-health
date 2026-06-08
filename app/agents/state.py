from __future__ import annotations
from typing import Annotated, Any, TypedDict
import operator
from app.schemas.pathology_input import PathologyInput
from app.schemas.sub_agent_output import SubAgentOutput


def merge_sub_agent_outputs(
    existing: list[SubAgentOutput],
    new: list[SubAgentOutput]
) -> list[SubAgentOutput]:
    """Custom reducer: accumulates outputs from parallel sub-agents."""
    return existing + new


class PathologyGraphState(TypedDict):
    """
    LangGraph state for the Pathology domain graph.

    Design principle: sub-agent outputs use a list with a custom reducer
    because all 5 sub-agents write to it CONCURRENTLY (fan-out pattern).
    Without the reducer, concurrent writes cause last-write-wins data loss.
    """
    # Input
    patient_input: PathologyInput

    # Parallel sub-agent outputs (accumulate via custom reducer)
    sub_agent_outputs: Annotated[list[SubAgentOutput], merge_sub_agent_outputs]

    # Domain aggregation outputs (written once by domain agent)
    domain_score: float
    wcds_weights: dict[str, float]
    critical_flags_all: list[dict]
    cross_domain_interaction_flags: list[str]

    # Final domain report (written by aggregator)
    domain_report: dict[str, Any]

    # Execution metadata
    errors: Annotated[list[str], operator.add]
    execution_log: Annotated[list[str], operator.add]
