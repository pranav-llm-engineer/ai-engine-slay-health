from __future__ import annotations
import json
import structlog
from langchain_core.messages import SystemMessage, HumanMessage

from app.agents.state import PathologyGraphState
from app.agents.llm_client import get_llm_client
from app.schemas.pathology_input import Sex
from app.schemas.sub_agent_output import SubAgentOutput
from app.scoring.wcds import compute_wcds

logger = structlog.get_logger(__name__)

# Sex-stratified, age-adjusted weights (from architecture spec)
WCDS_WEIGHTS_FEMALE_FERTILITY_AGE = {
    "PATH_FERTILITY": 0.35,
    "PATH_GENETIC": 0.30,
    "PATH_INFECTION": 0.20,
    "PATH_CHRONIC": 0.10,
    "PATH_LIFESTYLE": 0.05,
}

WCDS_WEIGHTS_MALE_FERTILITY_AGE = {
    "PATH_FERTILITY": 0.40,   # Semen analysis is primary
    "PATH_GENETIC": 0.25,
    "PATH_INFECTION": 0.20,
    "PATH_CHRONIC": 0.10,
    "PATH_LIFESTYLE": 0.05,
}

DOMAIN_AGGREGATOR_SYSTEM = """You are the Pathology Domain Aggregator for SlayHealth.
You receive structured outputs from 5 specialist sub-agents and perform Tree-of-Thought
cross-synthesis to identify emergent clinical patterns that no individual sub-agent
could detect in isolation.

Your ToT reasoning branches:
BRANCH A (Worst-Case): Assume all sub-agent flags represent concurrent pathology.
  Is this clinically coherent? Does the combination form a recognized syndrome?
BRANCH B (Independent): Treat each finding as independent. Compute cumulative probability.
BRANCH C (Confounded): Could one finding explain others?
  (e.g., hypothyroidism → anaemia + infertility + metabolic changes)
CONVERGENCE: Select the most parsimonious hypothesis consistent with ALL data.

Output JSON only. No markdown. Schema:
{
  "synthesis_hypothesis": "string — the most parsimonious clinical hypothesis",
  "branch_a_assessment": "string",
  "branch_b_assessment": "string",
  "branch_c_assessment": "string",
  "cross_sub_agent_patterns": ["list of identified cross-parameter patterns"],
  "priority_interventions": [
    {"rank": 1, "action": "string", "urgency": "IMMEDIATE|URGENT|ROUTINE", "rationale": "string"}
  ],
  "domain_narrative": "string — 5-7 sentence patient-friendly summary",
  "risk_tier": "CRITICAL|HIGH|MODERATE|LOW|NORMAL",
  "requires_radiology_cross_domain": true|false,
  "requires_genomics_cross_domain": true|false
}

NEVER provide a diagnosis. ALWAYS recommend specialist consultation for critical findings."""

def _build_domain_aggregator_prompt(state: PathologyGraphState, outputs_by_agent: dict[str, SubAgentOutput], wcds_score: float) -> str:
    """Builds the context string containing all agent summaries, flags, and the WCDS score."""
    patient = state["patient_input"]
    
    prompt = f"PATIENT: {patient.patient_id} | Age: {patient.age} | Sex: {patient.sex.value}\n"
    prompt += f"WCDS SCORE: {wcds_score}/100\n\n"
    prompt += "SUB-AGENT OUTPUTS:\n"
    
    for agent_id, output in outputs_by_agent.items():
        prompt += f"\n--- {agent_id} ---\n"
        prompt += f"Domain Score: {output.domain_score} | Risk Tier: {output.risk_tier.value}\n"
        prompt += f"Narrative Summary: {output.narrative_summary}\n"
        
        if output.critical_flags:
            flags = ", ".join([f"{f.parameter} ({f.urgency})" for f in output.critical_flags])
            prompt += f"Critical Flags: {flags}\n"
            
        if output.cross_parameter_patterns:
            patterns = ", ".join(output.cross_parameter_patterns)
            prompt += f"Cross-Parameter Patterns: {patterns}\n"
            
        if output.requires_domain_interaction:
            interactions = ", ".join(output.requires_domain_interaction)
            prompt += f"Requires Interactions: {interactions}\n"
            
    prompt += "\nINSTRUCTION: Analyze the above inputs using the specified Tree-of-Thought methodology and output the final synthesis JSON."
    return prompt

async def run_domain_aggregator(state: PathologyGraphState) -> dict:
    """
    Domain aggregator node. Receives all 5 sub-agent outputs and:
    1. Computes WCDS (mathematical aggregation)
    2. Invokes LLM for Tree-of-Thought cross-sub-agent synthesis
    3. Produces the final PathologyDomainReport
    """
    log = logger.bind(agent="PATH_DOMAIN", patient=state["patient_input"].patient_id)
    log.info("Domain aggregator starting", sub_agents_received=len(state["sub_agent_outputs"]))

    patient = state["patient_input"]
    outputs_by_agent = {o.agent_id: o for o in state["sub_agent_outputs"]}

    # Step 1: Mathematical WCDS
    weights = (WCDS_WEIGHTS_FEMALE_FERTILITY_AGE
               if patient.sex == Sex.FEMALE
               else WCDS_WEIGHTS_MALE_FERTILITY_AGE)

    wcds_score = compute_wcds(outputs_by_agent, weights)
    log.info("WCDS computed", score=wcds_score)

    # Step 2: Collect all critical flags
    all_critical_flags = []
    for output in state["sub_agent_outputs"]:
        all_critical_flags.extend([f.model_dump() for f in output.critical_flags])

    # Step 3: Tree-of-Thought synthesis via LLM
    tot_prompt = _build_domain_aggregator_prompt(state, outputs_by_agent, wcds_score)
    
    # Use gemini-2.5-pro to bypass deepseek rate limits
    llm = get_llm_client(temperature=0.15, model_override="google/gemini-2.5-pro")
    
    response = await llm.ainvoke([
        SystemMessage(content=DOMAIN_AGGREGATOR_SYSTEM),
        HumanMessage(content=tot_prompt),
    ], response_format={"type": "json_object"})
    
    raw_text = response.content.strip()

    if "```" in raw_text:
        raw_text = raw_text.split("```")[1]
        if raw_text.startswith("json"):
            raw_text = raw_text[4:]
        raw_text = raw_text.strip()

    try:
        domain_report = json.loads(raw_text)
        domain_report["wcds_score"] = wcds_score
        domain_report["patient_id"] = patient.patient_id
    except json.JSONDecodeError as e:
        log.error("Domain aggregator JSON error", error=str(e))
        domain_report = {"wcds_score": wcds_score, "error": str(e)}

    return {
        "domain_score": wcds_score,
        "wcds_weights": weights,
        "critical_flags_all": all_critical_flags,
        "domain_report": domain_report,
        "execution_log": [f"PATH_DOMAIN_AGGREGATOR completed | wcds={wcds_score}"],
    }
