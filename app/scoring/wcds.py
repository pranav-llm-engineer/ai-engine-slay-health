from app.schemas.sub_agent_output import SubAgentOutput


def compute_wcds(
    outputs_by_agent: dict[str, SubAgentOutput],
    weights: dict[str, float],
) -> float:
    """
    WCDS = Σᵢ (wᵢ × Sᵢ) / Σᵢ wᵢ
    Handles partial completion gracefully (missing sub-agents).
    """
    numerator = 0.0
    denominator = 0.0

    for agent_id, weight in weights.items():
        if agent_id in outputs_by_agent:
            numerator += weight * outputs_by_agent[agent_id].domain_score
            denominator += weight

    if denominator == 0:
        return 0.0

    return round(numerator / denominator, 2)
