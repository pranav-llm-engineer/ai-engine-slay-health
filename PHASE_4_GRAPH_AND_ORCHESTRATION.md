## 7. LangGraph Graph Construction — The Heart of the System

```python
# app/agents/pathology/graph.py
from __future__ import annotations
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

from app.agents.state import PathologyGraphState
from app.agents.pathology.sub_agents.genetic import run_genetic_sub_agent
from app.agents.pathology.sub_agents.fertility import run_fertility_sub_agent
from app.agents.pathology.sub_agents.chronic_health import run_chronic_health_sub_agent
from app.agents.pathology.sub_agents.infection import run_infection_sub_agent
from app.agents.pathology.sub_agents.lifestyle import run_lifestyle_sub_agent
from app.agents.pathology.domain_agent import run_domain_aggregator


def build_pathology_graph(checkpointer=None) -> StateGraph:
    """
    Constructs the LangGraph StateGraph for the Pathology Domain.

    Topology:
        START
          │
          ├──► genetic_agent ─────┐
          ├──► fertility_agent ───┤
          ├──► chronic_agent ─────┼──► domain_aggregator ──► END
          ├──► infection_agent ───┤
          └──► lifestyle_agent ───┘

    All 5 sub-agents execute in PARALLEL (LangGraph fan-out).
    domain_aggregator activates only after ALL 5 complete (fan-in).
    This is the correct pattern for the architecture spec's:
    "all 15 sub-agents run in parallel within their domains"
    """
    builder = StateGraph(PathologyGraphState)

    # Register all nodes
    builder.add_node("genetic_agent", run_genetic_sub_agent)
    builder.add_node("fertility_agent", run_fertility_sub_agent)
    builder.add_node("chronic_agent", run_chronic_health_sub_agent)
    builder.add_node("infection_agent", run_infection_sub_agent)
    builder.add_node("lifestyle_agent", run_lifestyle_sub_agent)
    builder.add_node("domain_aggregator", run_domain_aggregator)

    # Fan-out: START → all 5 sub-agents in parallel
    builder.add_edge(START, "genetic_agent")
    builder.add_edge(START, "fertility_agent")
    builder.add_edge(START, "chronic_agent")
    builder.add_edge(START, "infection_agent")
    builder.add_edge(START, "lifestyle_agent")

    # Fan-in: all 5 sub-agents → domain_aggregator
    # LangGraph waits for ALL incoming edges before activating a node
    builder.add_edge("genetic_agent", "domain_aggregator")
    builder.add_edge("fertility_agent", "domain_aggregator")
    builder.add_edge("chronic_agent", "domain_aggregator")
    builder.add_edge("infection_agent", "domain_aggregator")
    builder.add_edge("lifestyle_agent", "domain_aggregator")

    # Final output
    builder.add_edge("domain_aggregator", END)

    return builder.compile(checkpointer=checkpointer)


# Module-level singleton (created once at app startup via lifespan)
_graph_instance: StateGraph | None = None


def get_pathology_graph() -> StateGraph:
    global _graph_instance
    if _graph_instance is None:
        checkpointer = MemorySaver()  # Swap to RedisCheckpointer for prod
        _graph_instance = build_pathology_graph(checkpointer=checkpointer)
    return _graph_instance
```

### `app/agents/pathology/domain_agent.py` — WCDS Aggregation

```python
# app/agents/pathology/domain_agent.py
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
    llm = get_llm_client(temperature=0.15)
    response = await llm.ainvoke([
        SystemMessage(content=DOMAIN_AGGREGATOR_SYSTEM),
        HumanMessage(content=tot_prompt),
    ])

    try:
        domain_report = json.loads(response.content.strip())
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
  "requires_radiology_cross_domain": true/false,
  "requires_genomics_cross_domain": true/false
}

NEVER provide a diagnosis. ALWAYS recommend specialist consultation for critical findings."""
```

### `app/scoring/wcds.py`

```python
# app/scoring/wcds.py
from app.schemas.sub_agent_output import SubAgentOutput


def compute_wcds(
    outputs_by_agent: dict[str, SubAgentOutput],
    weights: dict[str, float],
) -> float:
    """
    WCDS = Σᵢ (wᵢ × Sᵢ) / Σᵢ wᵢ
    Handles partial completion gracefully (missing sub-agents).
    """
    numerator = 0.0
    denominator = 0.0

    for agent_id, weight in weights.items():
        if agent_id in outputs_by_agent:
            numerator += weight * outputs_by_agent[agent_id].domain_score
            denominator += weight

    if denominator == 0:
        return 0.0

    return round(numerator / denominator, 2)
```

---

