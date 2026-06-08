from __future__ import annotations
from app.schemas.pathology_input import PathologyInput
from app.agents.pathology.graph import get_pathology_graph
from app.agents.state import PathologyGraphState
import structlog

logger = structlog.get_logger(__name__)


class PathologyService:
    """
    Thin orchestration layer between FastAPI and LangGraph.
    Keeps the API layer clean — no LangGraph primitives leak into routes.
    """

    async def run_analysis(
        self,
        patient_input: PathologyInput,
        report_id: str,
    ) -> dict:
        graph = get_pathology_graph()

        initial_state: PathologyGraphState = {
            "patient_input": patient_input,
            "sub_agent_outputs": [],
            "domain_score": 0.0,
            "wcds_weights": {},
            "critical_flags_all": [],
            "cross_domain_interaction_flags": [],
            "domain_report": {},
            "errors": [],
            "execution_log": [],
        }

        config = {"configurable": {"thread_id": report_id}}

        # LangGraph async stream — fan-out parallel execution happens internally
        final_state = await graph.ainvoke(initial_state, config=config)

        logger.info(
            "Graph execution complete",
            report_id=report_id,
            wcds=final_state.get("domain_score"),
            errors=final_state.get("errors", []),
        )

        return {
            "report_id": report_id,
            "patient_id": patient_input.patient_id,
            "domain_score": final_state["domain_score"],
            "domain_report": final_state["domain_report"],
            "sub_agent_outputs": [o.model_dump() for o in final_state["sub_agent_outputs"]],
            "critical_flags": final_state["critical_flags_all"],
            "execution_log": final_state["execution_log"],
            "errors": final_state["errors"],
        }
