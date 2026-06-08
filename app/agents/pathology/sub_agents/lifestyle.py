from __future__ import annotations
import json
import structlog
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

from app.agents.state import PathologyGraphState
from app.agents.prompts.system_prompts import PATHOLOGY_LIFESTYLE_SYSTEM
from app.agents.llm_client import get_llm_client
from app.schemas.sub_agent_output import SubAgentOutput, RiskTier
from app.scoring.blri import compute_blri

logger = structlog.get_logger(__name__)


def _build_lifestyle_user_prompt(state: PathologyGraphState) -> str:
    """
    Layer 3 (Structured Data) + Layer 4 (CoT Instruction).
    """
    patient = state["patient_input"]
    blri = compute_blri(patient)

    lipids = patient.lipids
    glucose = patient.glucose
    iron = patient.iron_studies

    data_section = f"""
PATIENT: {patient.patient_id} | Age: {patient.age} | Sex: {patient.sex.value}
PRE-COMPUTED BLRI SCORE: {blri}/100 (HIGH = High modifiability/intervention urgency)

LIPID PATTERNS:
- Triglycerides: {lipids.triglycerides} mg/dL
- HDL: {lipids.hdl} mg/dL
- LDL: {lipids.ldl} mg/dL

GLYCAEMIC MARKERS:
- Fasting Glucose: {glucose.fasting_glucose} mg/dL
- HbA1c: {glucose.hba1c}%

INFLAMMATORY MARKERS:
- ESR: {patient.esr} mm/hr

NUTRITIONAL MARKERS:
- Ferritin: {iron.serum_ferritin} ng/mL
- Vitamin B12: {patient.vitamin_b12} pg/mL
"""

    cot_instruction = """
CHAIN-OF-THOUGHT REASONING SEQUENCE — follow this order exactly:

STEP 1: Modifiability Scoring. A high BLRI means the patient has high potential to improve via lifestyle interventions (diet/exercise). Note the primary areas for improvement.
STEP 2: Nutrition Deficiency Patterns. Analyze Ferritin and B12 for signs of dietary gaps (e.g. iron deficiency, vitamin B12 deficiency).
STEP 3: Inflammatory Markers. Assess ESR in conjunction with metabolic state (lipids/glucose).
STEP 4: Generate the output JSON matching the SubAgentOutput schema exactly. Use the pre-computed BLRI as domain_score. Prioritize interventions in `intervention_list`.

OUTPUT: Return ONLY the JSON matching SubAgentOutput schema. No markdown. No preamble.
"""
    return data_section + cot_instruction


async def run_lifestyle_sub_agent(state: PathologyGraphState) -> dict:
    log = logger.bind(agent="PATH_LIFESTYLE", patient=state["patient_input"].patient_id)
    log.info("Starting lifestyle sub-agent")

    try:
        llm = get_llm_client(temperature=0.1)

        messages = [
            SystemMessage(content=PATHOLOGY_LIFESTYLE_SYSTEM),
            HumanMessage(content=_build_lifestyle_user_prompt(state)),
        ]

        response = await llm.ainvoke(messages)
        raw_text = response.content.strip()

        if "```" in raw_text:
            raw_text = raw_text.split("```")[1]
            if raw_text.startswith("json"):
                raw_text = raw_text[4:]
            raw_text = raw_text.strip()

        output_dict = json.loads(raw_text)
        output_dict["agent_id"] = "PATH_LIFESTYLE"
        output_dict["patient_id"] = state["patient_input"].patient_id
        output = SubAgentOutput(**output_dict)

        log.info("Lifestyle sub-agent complete", score=output.domain_score, tier=output.risk_tier)

        return {
            "sub_agent_outputs": [output],
            "execution_log": [f"PATH_LIFESTYLE completed | score={output.domain_score} | tier={output.risk_tier.value}"],
        }

    except Exception as e:
        log.error("JSON parse error or validation error in lifestyle agent", error=str(e))
        fallback = SubAgentOutput(
            agent_id="PATH_LIFESTYLE",
            patient_id=state["patient_input"].patient_id,
            domain_score=0.0,
            risk_tier=RiskTier.CRITICAL,
            parameter_scores=[],
            critical_flags=[],
            cross_parameter_patterns=["AGENT_PARSE_ERROR"],
            narrative_summary="Lifestyle sub-agent encountered a parsing error. Manual review required.",
            intervention_list=["Manual clinical review required"],
            requires_domain_interaction=[],
        )
        return {
            "sub_agent_outputs": [fallback],
            "errors": [f"PATH_LIFESTYLE JSON parse error: {e}"],
        }
