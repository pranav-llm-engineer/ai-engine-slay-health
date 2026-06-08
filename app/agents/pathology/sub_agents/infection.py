from __future__ import annotations
import json
import structlog
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

from app.agents.state import PathologyGraphState
from app.agents.prompts.system_prompts import PATHOLOGY_INFECTION_SYSTEM
from app.agents.llm_client import get_llm_client
from app.schemas.sub_agent_output import SubAgentOutput, RiskTier
from app.scoring.idri import compute_idri

logger = structlog.get_logger(__name__)


def _build_infection_user_prompt(state: PathologyGraphState) -> str:
    """
    Layer 3 (Structured Data) + Layer 4 (CoT Instruction).
    """
    patient = state["patient_input"]
    idri = compute_idri(patient)

    infection = patient.infection
    urine = patient.urine

    data_section = f"""
PATIENT: {patient.patient_id} | Age: {patient.age} | Sex: {patient.sex.value}
PRE-COMPUTED IDRI SCORE: {idri}/100

INFECTION PANEL:
- VDRL Result: {infection.vdrl_result.value}
- HBsAg Result: {infection.hbsag_result.value} (S/CO: {infection.hbsag_sco})
- Anti-HCV Result: {infection.anti_hcv_result.value} (S/CO: {infection.anti_hcv_sco})
- HIV Antibody: {infection.hiv_antibody_result.value}
- HIV p24 Antigen: {infection.hiv_p24_result.value} (Combo S/CO: {infection.hiv_combo_sco})
- Rubella IgG: {infection.rubella_igg} IU/mL
- Rubella Immune: {infection.rubella_immune}

URINE ROUTINE:
- Appearance: {urine.appearance}
- Leukocyte Esterase: {urine.leukocyte_esterase}
- Nitrites: {urine.nitrites}
- Pus Cells (per hpf): {urine.pus_cells_per_hpf}
- Bacteria: {urine.bacteria}
- Yeast: {urine.yeast}
"""

    cot_instruction = """
CHAIN-OF-THOUGHT REASONING SEQUENCE — follow this order exactly:

STEP 1: Tier-1 Sensitive Data Handling. Check for HIV, HBsAg, HCV, or Syphilis. If positive, flag as CRITICAL with mandatory immediate referral and partner notification note.
STEP 2: Rubella Pre-Conception Flag. Evaluate Rubella immunity (females). If non-immune, note requirement for pre-conception vaccination.
STEP 3: Urine UTI Synthesis. Analyze urine markers (Nitrites, LE, Pus cells, Bacteria). Flag urinary tract infection indicators.
STEP 4: Generate the output JSON matching the SubAgentOutput schema exactly. Use the pre-computed IDRI as domain_score.

OUTPUT: Return ONLY the JSON matching SubAgentOutput schema. No markdown. No preamble.
"""
    return data_section + cot_instruction


async def run_infection_sub_agent(state: PathologyGraphState) -> dict:
    log = logger.bind(agent="PATH_INFECTION", patient=state["patient_input"].patient_id)
    log.info("Starting infection sub-agent")

    try:
        llm = get_llm_client(temperature=0.1)

        messages = [
            SystemMessage(content=PATHOLOGY_INFECTION_SYSTEM),
            HumanMessage(content=_build_infection_user_prompt(state)),
        ]

        response = await llm.ainvoke(messages)
        raw_text = response.content.strip()

        if "```" in raw_text:
            raw_text = raw_text.split("```")[1]
            if raw_text.startswith("json"):
                raw_text = raw_text[4:]
            raw_text = raw_text.strip()

        output_dict = json.loads(raw_text)
        output_dict["agent_id"] = "PATH_INFECTION"
        output_dict["patient_id"] = state["patient_input"].patient_id
        output = SubAgentOutput(**output_dict)

        log.info("Infection sub-agent complete", score=output.domain_score, tier=output.risk_tier)

        return {
            "sub_agent_outputs": [output],
            "execution_log": [f"PATH_INFECTION completed | score={output.domain_score} | tier={output.risk_tier.value}"],
        }

    except Exception as e:
        log.error("JSON parse error or validation error in infection agent", error=str(e))
        fallback = SubAgentOutput(
            agent_id="PATH_INFECTION",
            patient_id=state["patient_input"].patient_id,
            domain_score=0.0,
            risk_tier=RiskTier.CRITICAL,
            parameter_scores=[],
            critical_flags=[],
            cross_parameter_patterns=["AGENT_PARSE_ERROR"],
            narrative_summary="Infection sub-agent encountered a parsing error. Manual review required.",
            intervention_list=["Manual clinical review required"],
            requires_domain_interaction=[],
        )
        return {
            "sub_agent_outputs": [fallback],
            "errors": [f"PATH_INFECTION JSON parse error: {e}"],
        }
