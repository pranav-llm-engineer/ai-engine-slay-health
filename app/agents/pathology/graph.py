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
_graph_instance = None


def get_pathology_graph():
    global _graph_instance
    if _graph_instance is None:
        checkpointer = MemorySaver()  # Swap to RedisCheckpointer for prod
        _graph_instance = build_pathology_graph(checkpointer=checkpointer)
    return _graph_instance
