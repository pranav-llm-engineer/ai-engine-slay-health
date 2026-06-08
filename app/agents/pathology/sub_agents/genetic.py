from __future__ import annotations
import json
import structlog
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

from app.agents.state import PathologyGraphState
from app.agents.prompts.system_prompts import PATHOLOGY_GENETIC_SYSTEM
from app.agents.llm_client import get_llm_client
from app.schemas.sub_agent_output import SubAgentOutput, RiskTier
from app.scoring.hvrs import compute_hvrs

logger = structlog.get_logger(__name__)


def _build_genetic_user_prompt(state: PathologyGraphState) -> str:
    """
    Layer 3 (Structured Data) + Layer 4 (CoT Instruction).
    """
    patient = state["patient_input"]
    hvrs = compute_hvrs(patient)

    hb_hplc = patient.hb_hplc
    iron = patient.iron_studies

    data_section = f"""
PATIENT: {patient.patient_id} | Age: {patient.age} | Sex: {patient.sex.value}
PRE-COMPUTED HVRS SCORE: {hvrs}/100

HB-HPLC RAW PARAMETERS:
- HbA: {hb_hplc.hba}%
- HbA2: {hb_hplc.hba2}%
- HbF: {hb_hplc.hbf}%
- HbS: {hb_hplc.hbs}%
- HbC: {hb_hplc.hbc}%
- HbD: {hb_hplc.hbd}%
- HbE: {hb_hplc.hbe}%
- Total Hb: {hb_hplc.total_hb} g/dL
- Lab Interpretation: {hb_hplc.interpretation}

IRON STUDIES (For Iron-Thal Disambiguation):
- Serum Iron: {iron.serum_iron} µg/dL
- TIBC: {iron.tibc} µg/dL
- Transferrin Saturation: {iron.transferrin_saturation}%
- Serum Ferritin: {iron.serum_ferritin} ng/mL
"""

    cot_instruction = """
CHAIN-OF-THOUGHT REASONING SEQUENCE — follow this order exactly:

STEP 1: HbA2 Threshold Check. Normal HbA2 is <3.5%. If HbA2 ≥ 3.5%, strongly consider Beta-Thalassaemia Trait.
STEP 2: Iron-Thalassaemia Disambiguation Protocol. If Ferritin < 30 ng/mL AND HbA2 is 2.5–3.5%, flag that HbA2 might be falsely suppressed by iron deficiency.
STEP 3: Carrier Risk Flags. Check for HbS (Sickle), HbC, HbD, HbE variants. If any are present (>0%), classify as Trait/Carrier or Disease depending on proportion (e.g. HbS ~35-40% = Trait).
STEP 4: Generate the output JSON matching the SubAgentOutput schema exactly. Use the pre-computed HVRS as domain_score.

OUTPUT: Return ONLY the JSON matching SubAgentOutput schema. No markdown. No preamble.
"""
    return data_section + cot_instruction


async def run_genetic_sub_agent(state: PathologyGraphState) -> dict:
    log = logger.bind(agent="PATH_GENETIC", patient=state["patient_input"].patient_id)
    log.info("Starting genetic sub-agent")

    try:
        llm = get_llm_client(temperature=0.1)

        messages = [
            SystemMessage(content=PATHOLOGY_GENETIC_SYSTEM),
            HumanMessage(content=_build_genetic_user_prompt(state)),
        ]

        response = await llm.ainvoke(messages)
        raw_text = response.content.strip()

        if "```" in raw_text:
            raw_text = raw_text.split("```")[1]
            if raw_text.startswith("json"):
                raw_text = raw_text[4:]
            raw_text = raw_text.strip()

        output_dict = json.loads(raw_text)
        output_dict["agent_id"] = "PATH_GENETIC"
        output_dict["patient_id"] = state["patient_input"].patient_id
        output = SubAgentOutput(**output_dict)

        log.info("Genetic sub-agent complete", score=output.domain_score, tier=output.risk_tier)

        return {
            "sub_agent_outputs": [output],
            "execution_log": [f"PATH_GENETIC completed | score={output.domain_score} | tier={output.risk_tier.value}"],
        }

    except Exception as e:
        log.error("JSON parse error or validation error in genetic agent", error=str(e))
        fallback = SubAgentOutput(
            agent_id="PATH_GENETIC",
            patient_id=state["patient_input"].patient_id,
            domain_score=0.0,
            risk_tier=RiskTier.CRITICAL,
            parameter_scores=[],
            critical_flags=[],
            cross_parameter_patterns=["AGENT_PARSE_ERROR"],
            narrative_summary="Genetic sub-agent encountered a parsing error. Manual review required.",
            intervention_list=["Manual clinical review required"],
            requires_domain_interaction=[],
        )
        return {
            "sub_agent_outputs": [fallback],
            "errors": [f"PATH_GENETIC JSON parse error: {e}"],
        }
