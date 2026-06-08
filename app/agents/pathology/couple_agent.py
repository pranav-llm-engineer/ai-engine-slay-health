from typing import Any, Dict
import json
import structlog
from langchain_core.messages import SystemMessage, HumanMessage
from app.agents.llm_client import get_llm_client

logger = structlog.get_logger(__name__)

COUPLE_AGENT_SYSTEM = """You are the SlayHealth Couple Fertility Risk Aggregator.
Your task is to analyze the pathology domain reports of TWO prospective partners (Partner 1 and Partner 2) and synthesize a Combined Fertility Potential Index (CFPI) and identify cross-partner collision risks.

Focus on:
1. Genetic Collision: E.g., if both partners have Beta-Thalassemia trait (HbA2 >= 3.5%), flag as CRITICAL genetic risk.
2. Infectious Disease Transmission: E.g., if one partner is HBsAg positive and the other is non-immune (Anti-HBs negative, or no history), flag as HIGH risk. If the female is Rubella non-immune, flag as URGENT pre-conception.
3. Combined Fertility (CFPI): Synthesize a joint fertility score (0-100) based on Male Fertility Index (MFI) and female reproductive/thyroid/chronic indicators.

Output ONLY valid JSON matching this schema:
{
    "cfpi_score": float,
    "risk_tier": "CRITICAL|HIGH|MODERATE|LOW|NORMAL",
    "collision_flags": [
        {"risk_type": "GENETIC|INFECTION|FERTILITY", "message": "string", "urgency": "IMMEDIATE|URGENT|ROUTINE"}
    ],
    "couple_narrative": "string - 3-5 sentence patient-friendly summary",
    "joint_interventions": ["string"]
}
"""

async def run_couple_aggregator(partner_1_report: Dict[str, Any], partner_2_report: Dict[str, Any]) -> Dict[str, Any]:
    log = logger.bind(agent="PATH_COUPLE")
    log.info("Starting couple aggregator")

    prompt = f"""
PARTNER 1 REPORT (Patient: {partner_1_report.get('patient_id')}):
{json.dumps(partner_1_report, indent=2)}

PARTNER 2 REPORT (Patient: {partner_2_report.get('patient_id')}):
{json.dumps(partner_2_report, indent=2)}

Synthesize the Combined Fertility Potential Index and identify cross-partner collisions.
    """

    llm = get_llm_client(temperature=0.1)
    
    try:
        response = await llm.ainvoke([
            SystemMessage(content=COUPLE_AGENT_SYSTEM),
            HumanMessage(content=prompt)
        ])
        
        raw_text = response.content.strip()
        if "```" in raw_text:
            raw_text = raw_text.split("```")[1]
            if raw_text.startswith("json"):
                raw_text = raw_text[4:]
            raw_text = raw_text.strip()
            
        result = json.loads(raw_text)
        log.info("Couple aggregator complete", cfpi=result.get("cfpi_score"))
        return result
    except Exception as e:
        log.error("Couple aggregator error", error=str(e))
        return {
            "cfpi_score": 0.0,
            "risk_tier": "CRITICAL",
            "collision_flags": [{"risk_type": "SYSTEM", "message": "Failed to analyze couple data.", "urgency": "IMMEDIATE"}],
            "couple_narrative": "An error occurred during couple synthesis.",
            "joint_interventions": []
        }
