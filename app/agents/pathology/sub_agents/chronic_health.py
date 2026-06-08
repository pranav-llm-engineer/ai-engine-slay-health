from __future__ import annotations
import json
import structlog
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

from app.agents.state import PathologyGraphState
from app.agents.prompts.system_prompts import PATHOLOGY_CHRONIC_SYSTEM
from app.agents.llm_client import get_llm_client
from app.schemas.sub_agent_output import SubAgentOutput, RiskTier
from app.scoring.mohs import compute_mohs

logger = structlog.get_logger(__name__)


def _build_chronic_user_prompt(state: PathologyGraphState) -> str:
    """
    Layer 3 (Structured Data) + Layer 4 (CoT Instruction).
    """
    patient = state["patient_input"]
    mohs = compute_mohs(patient)

    thyroid = patient.thyroid
    glucose = patient.glucose
    lipids = patient.lipids
    kidney = patient.kidneys
    liver = patient.liver
    cbc = patient.cbc

    data_section = f"""
PATIENT: {patient.patient_id} | Age: {patient.age} | Sex: {patient.sex.value}
PRE-COMPUTED MOHS SCORE: {mohs}/100

THYROID PANEL:
- TSH: {thyroid.tsh} µIU/mL
- Total T3: {thyroid.t3_total} ng/dL
- Total T4: {thyroid.t4_total} µg/dL
- Free T3: {thyroid.ft3} pg/mL
- Free T4: {thyroid.ft4} ng/dL

GLUCOSE / METABOLIC:
- Fasting Glucose: {glucose.fasting_glucose} mg/dL
- Random Glucose: {glucose.random_glucose} mg/dL
- HbA1c: {glucose.hba1c}%
- Estimated Average Glucose (eAG): {glucose.eag} mg/dL

LIPID PROFILE:
- Total Cholesterol: {lipids.total_cholesterol} mg/dL
- HDL: {lipids.hdl} mg/dL
- LDL: {lipids.ldl} mg/dL
- Triglycerides: {lipids.triglycerides} mg/dL

KIDNEY PANEL:
- Creatinine: {kidney.creatinine} mg/dL
- BUN: {kidney.bun} mg/dL
- eGFR: {kidney.egfr} mL/min/1.73m²

LIVER PANEL:
- Total Bilirubin: {liver.total_bilirubin} mg/dL
- SGOT/AST: {liver.sgot_ast} U/L
- SGPT/ALT: {liver.sgpt_alt} U/L

HAEMATOLOGY (CBC Highlights):
- Hemoglobin: {cbc.hemoglobin} g/dL
- RBC: {cbc.rbc} mill/µL
- WBC: {cbc.wbc} thou/µL
- Platelet Count: {cbc.platelet_count} thou/µL

VITAMIN B12: {patient.vitamin_b12} pg/mL
"""

    cot_instruction = """
CHAIN-OF-THOUGHT REASONING SEQUENCE — follow this order exactly:

STEP 1: FT4-TSH Correlation. Evaluate TSH and FT4 together to classify thyroid status (e.g., subclinical vs. overt hypothyroidism).
STEP 2: HbA1c-HPLC Interaction Flag. If Hb-HPLC variants exist (you must deduce or flag dependency), note that HbA1c may be unreliable. Evaluate metabolic markers (FBS, HbA1c).
STEP 3: Organ Function Composite. Review liver (AST/ALT) and kidney (eGFR, Creatinine) to check for systemic organ health.
STEP 4: Generate the output JSON matching the SubAgentOutput schema exactly. Use the pre-computed MOHS as domain_score.

OUTPUT: Return ONLY the JSON matching SubAgentOutput schema. No markdown. No preamble.
"""
    return data_section + cot_instruction


async def run_chronic_health_sub_agent(state: PathologyGraphState) -> dict:
    log = logger.bind(agent="PATH_CHRONIC", patient=state["patient_input"].patient_id)
    log.info("Starting chronic health sub-agent")

    try:
        llm = get_llm_client(temperature=0.1)

        messages = [
            SystemMessage(content=PATHOLOGY_CHRONIC_SYSTEM),
            HumanMessage(content=_build_chronic_user_prompt(state)),
        ]

        response = await llm.ainvoke(messages)
        raw_text = response.content.strip()

        if "```" in raw_text:
            raw_text = raw_text.split("```")[1]
            if raw_text.startswith("json"):
                raw_text = raw_text[4:]
            raw_text = raw_text.strip()

        output_dict = json.loads(raw_text)
        output_dict["agent_id"] = "PATH_CHRONIC"
        output_dict["patient_id"] = state["patient_input"].patient_id
        output = SubAgentOutput(**output_dict)

        log.info("Chronic health sub-agent complete", score=output.domain_score, tier=output.risk_tier)

        return {
            "sub_agent_outputs": [output],
            "execution_log": [f"PATH_CHRONIC completed | score={output.domain_score} | tier={output.risk_tier.value}"],
        }

    except Exception as e:
        log.error("JSON parse error or validation error in chronic health agent", error=str(e))
        fallback = SubAgentOutput(
            agent_id="PATH_CHRONIC",
            patient_id=state["patient_input"].patient_id,
            domain_score=0.0,
            risk_tier=RiskTier.CRITICAL,
            parameter_scores=[],
            critical_flags=[],
            cross_parameter_patterns=["AGENT_PARSE_ERROR"],
            narrative_summary="Chronic health sub-agent encountered a parsing error. Manual review required.",
            intervention_list=["Manual clinical review required"],
            requires_domain_interaction=[],
        )
        return {
            "sub_agent_outputs": [fallback],
            "errors": [f"PATH_CHRONIC JSON parse error: {e}"],
        }
