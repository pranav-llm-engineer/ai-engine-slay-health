from __future__ import annotations
import json
import structlog
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

from app.agents.state import PathologyGraphState
from app.agents.prompts.system_prompts import PATHOLOGY_FERTILITY_SYSTEM
from app.agents.llm_client import get_llm_client
from app.schemas.pathology_input import Sex
from app.schemas.sub_agent_output import SubAgentOutput, RiskTier
from app.scoring.mfi import compute_mfi

logger = structlog.get_logger(__name__)


def _build_fertility_user_prompt(state: PathologyGraphState) -> str:
    """
    Layer 3 (Structured Data) + Layer 4 (CoT Instruction).
    The math scores are pre-computed and injected here — the LLM interprets,
    not calculates. This is the correct division of labor.
    """
    patient = state["patient_input"]
    sex = patient.sex

    if sex == Sex.MALE:
        semen = patient.semen
        if not semen:
            mfi = 0.0
            data_section = "ERROR: Male patient missing semen analysis."
        else:
            mfi = compute_mfi(semen)
            data_section = f"""
PATIENT: {patient.patient_id} | Age: {patient.age} | Sex: Male
PRE-COMPUTED MFI SCORE: {mfi}/100

SEMEN ANALYSIS — RAW PARAMETERS (WHO 2021 reference ranges in parentheses):
- Volume: {semen.volume} mL (≥1.5 mL)
- Sperm Concentration: {semen.sperm_concentration} mill/mL (≥16 mill/mL)
- Total Sperm Count: {semen.total_sperm_count} mill/ejaculate (≥39 mill/ejac)
- Total Motility: {semen.total_motility_pct}% (≥42%)
- Progressive Motility: {semen.progressive_motility_pct}% (≥30%)
- Non-Progressive Motility: {semen.non_progressive_motility_pct}%
- Immotility: {semen.immotility_pct}%
- TMSC: {semen.tmsc} million (optimum ≥40M; WHO minimum 16M×vol)
- Normal Morphology: {semen.normal_morphology_pct}% (Kruger strict ≥4%)
- Head Defects: {semen.head_defects_pct}%
- Midpiece Defects: {semen.midpiece_defects_pct}%
- Tail Defects: {semen.tail_defects_pct}%
- Vitality: {semen.vitality_pct}% (≥54%)
- pH: {semen.ph} (7.2–8.0)
- Lab Interpretation: {semen.interpretation}
"""
    else:
        rubella = patient.infection.rubella_igg
        data_section = f"""
PATIENT: {patient.patient_id} | Age: {patient.age} | Sex: Female
RUBELLA IgG: {rubella} IU/mL (≥10 = Immune)
RUBELLA STATUS: {"IMMUNE" if (rubella or 0) >= 10 else "NON-IMMUNE — PRE-CONCEPTION VACCINATION REQUIRED"}

NOTE: Female fertility assessment (IFS) is primarily a Radiology domain function.
Your role here is: (1) Rubella immunity status for pre-conception risk, (2) any
hormonal markers available in pathology (TSH-fertility interaction is handled by
Chronic Health sub-agent — flag requires_domain_interaction if TSH is abnormal).
"""

    cot_instruction = """
CHAIN-OF-THOUGHT REASONING SEQUENCE — follow this order exactly:

STEP 1: Classify each semen parameter against WHO 2021 criteria. Note which
parameters are below minimum threshold vs. below optimum (different clinical weight).

STEP 2: Identify the PRIMARY fertility diagnosis pattern:
- All motility parameters low → Asthenozoospermia
- Concentration low → Oligozoospermia
- Morphology isolated → Teratozoospermia
- Multiple parameters → Oligo-astheno-teratozoospermia (OAT)
- All normal → Normozoospermia

STEP 3: Assess severity using the TMSC (Total Motile Sperm Count) — this single
number is the best predictor of natural conception. Classify:
- TMSC ≥ 20M = Moderate subfertility
- TMSC 5–20M = Significant subfertility
- TMSC < 5M = Severe; IUI unlikely to succeed; IVF/ICSI range

STEP 4: Identify cross-parameter patterns:
- Are midpiece defects prominent? → Consider mitochondrial dysfunction, oxidative stress
- High head defects? → Consider genetic etiology (Y-chromosome microdeletion risk)
- Low vitality with low motility? → Necrozoospermia component

STEP 5: Generate the output JSON. domain_score = the pre-computed MFI value (use 100 for females or default to 100).
intervention_list should be MODALITY-SPECIFIC: lifestyle (antioxidants, heat avoidance),
medical (hormonal evaluation), procedural (varicocele assessment, genetic testing).

OUTPUT: Return ONLY the JSON matching SubAgentOutput schema. No markdown. No preamble.
"""

    return data_section + cot_instruction


async def run_fertility_sub_agent(state: PathologyGraphState) -> dict:
    """
    LangGraph node function. Returns a dict with keys matching PathologyGraphState.
    The 'sub_agent_outputs' key will be APPENDED (not replaced) by the reducer.
    """
    log = logger.bind(agent="PATH_FERTILITY", patient=state["patient_input"].patient_id)
    log.info("Starting fertility sub-agent")

    try:
        llm = get_llm_client(temperature=0.1)  # Low temp for clinical consistency

        messages = [
            SystemMessage(content=PATHOLOGY_FERTILITY_SYSTEM),
            HumanMessage(content=_build_fertility_user_prompt(state)),
        ]

        response = await llm.ainvoke(messages)
        raw_text = response.content.strip()

        # Robust JSON extraction — strip any accidental markdown wrapping
        if "```" in raw_text:
            raw_text = raw_text.split("```")[1]
            if raw_text.startswith("json"):
                raw_text = raw_text[4:]
            raw_text = raw_text.strip()

        output_dict = json.loads(raw_text)
        output_dict["agent_id"] = "PATH_FERTILITY"
        output_dict["patient_id"] = state["patient_input"].patient_id
        output = SubAgentOutput(**output_dict)

        log.info("Fertility sub-agent complete", score=output.domain_score, tier=output.risk_tier)

        return {
            "sub_agent_outputs": [output],
            "execution_log": [f"PATH_FERTILITY completed | score={output.domain_score} | tier={output.risk_tier.value}"],
        }

    except Exception as e:
        log.error("JSON parse error or validation error in fertility agent", error=str(e))
        # Graceful degradation: return a placeholder rather than crashing the graph
        fallback = SubAgentOutput(
            agent_id="PATH_FERTILITY",
            patient_id=state["patient_input"].patient_id,
            domain_score=0.0,
            risk_tier=RiskTier.CRITICAL,
            parameter_scores=[],
            critical_flags=[],
            cross_parameter_patterns=["AGENT_PARSE_ERROR"],
            narrative_summary="Fertility sub-agent encountered a parsing error. Manual review required.",
            intervention_list=["Manual clinical review required"],
            requires_domain_interaction=[],
        )
        return {
            "sub_agent_outputs": [fallback],
            "errors": [f"PATH_FERTILITY JSON parse error: {e}"],
        }
