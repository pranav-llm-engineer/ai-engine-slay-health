import numpy as np
from dataclasses import dataclass
from typing import Literal


ClinicalUrgency = Literal["routine", "fertility_critical", "life_threatening"]

ALPHA_MAP: dict[ClinicalUrgency, float] = {
    "routine": 1.0,
    "fertility_critical": 1.5,
    "life_threatening": 2.0,
}


@dataclass(frozen=True)
class ReferenceSpec:
    lower: float
    upper: float
    optimum: float               # Physiological optimum — NOT midpoint
    urgency: ClinicalUrgency = "routine"
    adverse_side: Literal["high", "low", "both"] = "both"
    asymmetry_factor: float = 1.0  # >1.0 = steeper penalty on adverse side


def gaussian_penalty_score(
    value: float,
    spec: ReferenceSpec,
) -> float:
    """
    GPS(x) = 100 × exp(−α × ((x − μ_opt) / σ_ref)²)

    Asymmetric variant: steeper penalty on adverse side.
    Scores 0–100. Score 100 = at optimum; Score 0 = extreme deviation.
    """
    alpha = ALPHA_MAP[spec.urgency]
    sigma_ref = (spec.upper - spec.lower) / 2.0  # Two-sigma interpretation (1.0 deviation = edge of reference range)

    deviation = (value - spec.optimum) / sigma_ref

    # Apply asymmetry: amplify penalty on the clinically adverse side
    if spec.adverse_side == "high" and deviation > 0:
        deviation *= spec.asymmetry_factor
    elif spec.adverse_side == "low" and deviation < 0:
        deviation *= spec.asymmetry_factor
    elif spec.adverse_side == "both":
        deviation *= spec.asymmetry_factor

    score = 100.0 * float(np.exp(-0.1 * alpha * deviation**2))
    return round(max(0.0, min(100.0, score)), 2)


def flag_parameter(value: float, spec: ReferenceSpec) -> str:
    """Returns a clinical flag string for a parameter value."""
    if abs(value - spec.optimum) < 0.01:
        return "OPTIMAL"
    deviation = (value - spec.optimum) / ((spec.upper - spec.lower) / 6.0)
    if deviation > 3.0:
        return "CRITICAL_HIGH"
    elif deviation < -3.0:
        return "CRITICAL_LOW"
    elif deviation > 0:
        return "ABOVE_OPTIMUM"
    else:
        return "BELOW_OPTIMUM"
