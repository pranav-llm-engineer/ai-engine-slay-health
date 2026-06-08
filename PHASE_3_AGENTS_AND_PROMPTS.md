## 5. LangGraph State — The Shared Memory Backbone

```python
# app/agents/state.py
from __future__ import annotations
from typing import Annotated, Any, TypedDict
import operator
from app.schemas.pathology_input import PathologyInput
from app.schemas.sub_agent_output import SubAgentOutput


def merge_sub_agent_outputs(
    existing: list[SubAgentOutput],
    new: list[SubAgentOutput]
) -> list[SubAgentOutput]:
    """Custom reducer: accumulates outputs from parallel sub-agents."""
    return existing + new


class PathologyGraphState(TypedDict):
    """
    LangGraph state for the Pathology domain graph.

    Design principle: sub-agent outputs use a list with a custom reducer
    because all 5 sub-agents write to it CONCURRENTLY (fan-out pattern).
    Without the reducer, concurrent writes cause last-write-wins data loss.
    """
    # Input
    patient_input: PathologyInput

    # Parallel sub-agent outputs (accumulate via custom reducer)
    sub_agent_outputs: Annotated[list[SubAgentOutput], merge_sub_agent_outputs]

    # Domain aggregation outputs (written once by domain agent)
    domain_score: float
    wcds_weights: dict[str, float]
    critical_flags_all: list[dict]
    cross_domain_interaction_flags: list[str]

    # Final domain report (written by aggregator)
    domain_report: dict[str, Any]

    # Execution metadata
    errors: Annotated[list[str], operator.add]
    execution_log: Annotated[list[str], operator.add]
```

---

## 6. The Five Pathology Sub-Agents

Each sub-agent follows the exact same four-layer prompt architecture from the design doc. Below is the full implementation pattern — shown in detail for the **Fertility Sub-Agent**, then summarized for the others.

### `app/agents/prompts/system_prompts.py`

```python
# app/agents/prompts/system_prompts.py

CONSTITUTIONAL_CONSTRAINTS = """
HARD CONSTRAINT 1 — NO DIAGNOSIS: You are an AI clinical decision support system.
You MUST NEVER provide a definitive clinical diagnosis. All outputs are risk scores
and probabilistic interpretations. Every critical finding MUST include a mandatory
clinician referral flag. You interpret; physicians diagnose.

HARD CONSTRAINT 2 — DATA PARTITIONING: You have access ONLY to the patient data
explicitly provided in this request. Never fabricate or assume additional patient data.

HARD CONSTRAINT 3 — STRUCTURED OUTPUT ONLY: Your response must be valid JSON
matching the SubAgentOutput schema exactly. Do not include any text outside the JSON.
Do not wrap in markdown code blocks. Pure JSON only.

HARD CONSTRAINT 4 — MEDICAL SAFETY LANGUAGE: Use probabilistic language throughout.
"Findings are consistent with...", "Risk is elevated for...", "Recommend evaluation
by specialist for...". Never use definitive language like "You have X disease."
"""

PATHOLOGY_FERTILITY_SYSTEM = f"""You are the Pathology Fertility Analysis Sub-Agent for SlayHealth,
a premarital health intelligence platform. Your medical specialty scope is:
male fertility assessment via WHO 2021 semen analysis parameters, Rubella IgG
immunity status for females, and cross-parameter fertility risk patterns.

Your output drives the Male Fertility Index (MFI) and Female Infectious Immunity
components of the Combined Fertility Potential Index (CFPI).

{CONSTITUTIONAL_CONSTRAINTS}"""

PATHOLOGY_GENETIC_SYSTEM = f"""You are the Pathology Genetic Analysis Sub-Agent for SlayHealth.
Your specialty scope is haemoglobinopathy risk assessment via Hb-HPLC variant analysis,
iron studies cross-referencing, and carrier status interpretation using South Asian
population priors (beta-thalassaemia carrier rate 3-17%, sickle cell trait 1-35%).

You implement the Iron-Thalassaemia Disambiguation Protocol: if Ferritin < 30 ng/mL
AND HbA2 is 2.5–3.5%, you MUST flag "HbA2 may be falsely suppressed — repeat after
iron repletion before ruling out beta-thalassaemia trait."

{CONSTITUTIONAL_CONSTRAINTS}"""

PATHOLOGY_CHRONIC_SYSTEM = f"""You are the Pathology Chronic Health Analysis Sub-Agent for SlayHealth.
Your scope: metabolic syndrome markers (HbA1c, glucose, lipids), organ health
(LFT, KFT, eGFR), thyroid function (full panel including TSH-FT4 correlation),
haematological health (CBC patterns), and B12 status.

Key cross-parameter rules:
1. If HbA1c is reported with Hb-HPLC showing structural variants (HbS/HbC/HbE),
   flag: "HbA1c may be unreliable — consider fructosamine assay."
2. TSH interpretation must be contextualized by age, sex, and pregnancy planning.
3. FT4 must be read WITH TSH — not independently.

{CONSTITUTIONAL_CONSTRAINTS}"""

PATHOLOGY_INFECTION_SYSTEM = f"""You are the Pathology Infection Risk Sub-Agent for SlayHealth.
Your scope: HIV (4th-gen combo + differentiation), HBsAg (hepatitis B), Anti-HCV
(hepatitis C), VDRL/RPR (syphilis), Rubella IgG (immunity), and urine microscopy
for UTI indicators.

TIER-1 SENSITIVE DATA PROTOCOL: HIV, HBsAg, HCV positive findings are classified
as Tier-1 Sensitive. Your narrative must ALWAYS include: "This finding requires
immediate referral to an infectious disease specialist and partner notification
per applicable public health guidelines."

{CONSTITUTIONAL_CONSTRAINTS}"""

PATHOLOGY_LIFESTYLE_SYSTEM = f"""You are the Pathology Lifestyle Analysis Sub-Agent for SlayHealth.
Your scope: biochemical lifestyle risk indicators — lipid patterns (TG, HDL, LDL
as proxies for diet/exercise), glycaemic markers (FBS, HbA1c as proxy for metabolic
health), ESR as inflammatory proxy, ferritin trends, and CBC patterns suggesting
nutritional deficiencies.

You produce the Biochemical Lifestyle Risk Index (BLRI) — a modifiability-focused
score where HIGH score = HIGH lifestyle modification potential (not risk). The BLRI
drives intervention urgency, prioritizing changes the patient can make TODAY.

{CONSTITUTIONAL_CONSTRAINTS}"""
```

### `app/agents/pathology/sub_agents/fertility.py` — Full Implementation

```python
# app/agents/pathology/sub_agents/fertility.py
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
from app.scoring.gps import gaussian_penalty_score, ReferenceSpec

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

STEP 5: Generate the output JSON. domain_score = the pre-computed MFI value.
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
            "execution_log": [f"PATH_FERTILITY completed | score={output.domain_score} | tier={output.risk_tier}"],
        }

    except json.JSONDecodeError as e:
        log.error("JSON parse error in fertility agent", error=str(e))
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
```

### Summary of Remaining Sub-Agents

Each follows the same pattern — only the system prompt, user prompt builder, and pre-computed score differ:

| Sub-Agent | File | Pre-computed Score | Key CoT Steps |
|-----------|------|--------------------|---------------|
| `run_genetic_sub_agent` | `genetic.py` | HVRS via iron-HPLC disambiguation logic | HbA2 threshold check, iron-thal disambiguation, carrier risk flags |
| `run_chronic_health_sub_agent` | `chronic_health.py` | MOHS via GPS across TSH, HbA1c, LFT, KFT, CBC | FT4-TSH correlation, HbA1c-HPLC interaction flag, organ function composite |
| `run_infection_sub_agent` | `infection.py` | IDRI via binary logic on reactive/detected flags | Tier-1 sensitive data handling, Rubella pre-conception flag, urine UTI synthesis |
| `run_lifestyle_sub_agent` | `lifestyle.py` | BLRI via GPS on TG, HDL, glucose, ferritin, ESR | Modifiability scoring, nutrition deficiency patterns, inflammatory markers |

---

## 8. LLM Client — OpenRouter Wrapper

```python
# app/agents/llm_client.py
from functools import lru_cache
from langchain_openai import ChatOpenAI
from app.core.config import get_settings


@lru_cache(maxsize=4)
def get_llm_client(temperature: float = 0.1) -> ChatOpenAI:
    """
    Returns a cached ChatOpenAI instance pointed at OpenRouter.
    Uses base_url override — standard LangChain OpenAI client works
    with OpenRouter out of the box via this pattern.
    """
    settings = get_settings()
    return ChatOpenAI(
        model=settings.PATHOLOGY_MODEL,
        api_key=settings.OPENROUTER_API_KEY,
        base_url=settings.OPENROUTER_BASE_URL,
        temperature=temperature,
        max_tokens=4096,
        model_kwargs={
            "extra_headers": {
                "HTTP-Referer": "https://slay.health",
                "X-Title": "SlayHealth Pathology Agent",
            }
        },
    )
```

---

