from pydantic import BaseModel, Field
from typing import Literal, Any
from enum import Enum


class RiskTier(str, Enum):
    CRITICAL = "CRITICAL"        # Immediate medical attention required
    HIGH = "HIGH"                # Significant risk, urgent referral
    MODERATE = "MODERATE"        # Elevated risk, monitoring needed
    LOW = "LOW"                  # Minor concerns, routine follow-up
    NORMAL = "NORMAL"            # Within optimal range


class KeyInsight(BaseModel):
    insight_type: Literal["POSITIVE", "NEGATIVE", "NEUTRAL"]
    description: str = Field(..., description="A 1-2 sentence description of a key clinical insight (e.g. praising optimal levels or noting a specific risk).")


class CriticalFlag(BaseModel):
    parameter: str
    value: Any
    message: str
    urgency: Literal["IMMEDIATE", "URGENT", "ROUTINE"]
    referral_required: bool = True


class ParameterScore(BaseModel):
    param: str
    raw_value: Any
    unit: str
    gps_score: float = Field(..., ge=0, le=100)
    flag: Literal["OPTIMAL", "ABOVE_OPTIMUM", "BELOW_OPTIMUM", "CRITICAL_HIGH", "CRITICAL_LOW"]
    clinical_note: str


class SubAgentOutput(BaseModel):
    """Universal output schema for all 5 pathology sub-agents."""
    agent_id: str                # e.g. "PATH_GENETIC", "PATH_FERTILITY"
    patient_id: str
    domain_score: float = Field(..., ge=0, le=100)
    risk_tier: RiskTier
    parameter_scores: list[ParameterScore]
    critical_flags: list[CriticalFlag]
    cross_parameter_patterns: list[str]  # e.g. ["Iron-Thalassaemia disambiguation triggered"]
    narrative_summary: str       # 3-5 sentence plain-English summary
    key_insights: list[KeyInsight] = Field(default_factory=list, description="Key insights highlighting both POSITIVE (good/optimal) and NEGATIVE (bad/abnormal) findings.")
    intervention_list: list[str] # Prioritized action items
    requires_domain_interaction: list[str]  # Which other sub-agents to cross-ref
    metadata: dict = Field(default_factory=dict)
