## 9. FastAPI Application

### `app/main.py` — App Factory with Lifespan

```python
# app/main.py
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import structlog

from app.core.config import get_settings
from app.core.logging import configure_logging
from app.api.v1.pathology import router as pathology_router
from app.api.v1.health import router as health_router
from app.api.v1.ingestion import router as ingestion_router
from app.agents.pathology.graph import get_pathology_graph

logger = structlog.get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Startup: warm up the LangGraph graph instance.
    The graph compile step is expensive (builds the Pregel executor).
    Doing it here means zero cold-start penalty on the first request.
    """
    configure_logging()
    settings = get_settings()
    logger.info("SlayHealth Pathology Agent starting", env=settings.APP_ENV)

    # Warm up graph
    _ = get_pathology_graph()
    logger.info("LangGraph pathology graph compiled and ready")

    yield  # App is running

    logger.info("SlayHealth Pathology Agent shutting down")


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="SlayHealth Pathology Agent API",
        description="AI-powered pathology domain analysis for premarital health intelligence",
        version="0.1.0",
        lifespan=lifespan,
        docs_url="/docs" if settings.APP_ENV == "development" else None,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"] if settings.APP_ENV == "development" else ["https://slay.health"],
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    app.include_router(pathology_router, prefix="/api/v1/pathology", tags=["Pathology"])
    app.include_router(health_router, prefix="/api/v1", tags=["Health"])

    return app


app = create_app()
```

### `app/api/v1/pathology.py` — Endpoints

```python
# app/api/v1/pathology.py
from __future__ import annotations
import uuid
from fastapi import APIRouter, HTTPException, BackgroundTasks
from fastapi.responses import JSONResponse
import structlog

from app.schemas.api_models import AnalyzePathologyRequest, AnalyzePathologyResponse
from app.services.pathology_service import PathologyService
from app.services.report_store import get_report_store

app.include_router(ingestion_router, prefix="/api/v1/ingestion", tags=["Ingestion"])

router = APIRouter()
logger = structlog.get_logger(__name__)


@router.post("/analyze", response_model=AnalyzePathologyResponse)
async def analyze_pathology(
    request: AnalyzePathologyRequest,
) -> AnalyzePathologyResponse:
    """
    Primary endpoint: run the full 5-sub-agent + domain aggregator pipeline
    synchronously. Returns the complete PathologyDomainReport.

    Target latency: < 12 seconds (all sub-agents parallel + aggregator).
    """
    report_id = str(uuid.uuid4())
    log = logger.bind(report_id=report_id, patient=request.patient_input.patient_id)
    log.info("Pathology analysis request received")

    service = PathologyService()
    try:
        result = await service.run_analysis(
            patient_input=request.patient_input,
            report_id=report_id,
        )
        log.info("Analysis complete", wcds=result.get("domain_score"))
        return AnalyzePathologyResponse(
            report_id=report_id,
            status="completed",
            domain_report=result,
        )
    except Exception as e:
        log.error("Analysis failed", error=str(e))
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")


@router.post("/analyze/async", status_code=202)
async def analyze_pathology_async(
    request: AnalyzePathologyRequest,
    background_tasks: BackgroundTasks,
) -> dict:
    """
    Async endpoint: accept request, return report_id immediately,
    run analysis in background. Poll /report/{report_id} for results.
    """
    report_id = str(uuid.uuid4())
    store = get_report_store()
    store.set_pending(report_id)

    async def _run():
        service = PathologyService()
        result = await service.run_analysis(
            patient_input=request.patient_input,
            report_id=report_id,
        )
        store.set_completed(report_id, result)

    background_tasks.add_task(_run)
    return {"report_id": report_id, "status": "processing", "poll_url": f"/api/v1/pathology/report/{report_id}"}


@router.get("/report/{report_id}")
async def get_report(report_id: str):
    """Poll for async analysis results."""
    store = get_report_store()
    report = store.get(report_id)
    if report is None:
        raise HTTPException(status_code=404, detail="Report not found")
    return report
```

### `app/services/pathology_service.py`

```python
# app/services/pathology_service.py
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
```

---

## 10. Streamlit Test Frontend

```python
# frontend/streamlit_app.py
"""
SlayHealth Pathology Agent — Test Frontend
Usage: streamlit run frontend/streamlit_app.py
"""
import json
import asyncio
import httpx
import streamlit as st
import plotly.graph_objects as go
from pathlib import Path

API_BASE = "http://localhost:8000/api/v1"

# ─── Load test fixtures ────────────────────────────────────────────────────────
FIXTURES_DIR = Path(__file__).parent.parent / "tests" / "fixtures"

def load_fixture(name: str) -> dict:
    return json.loads((FIXTURES_DIR / f"{name}.json").read_text())


# ─── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="SlayHealth — Pathology Agent Tester",
    page_icon="🧬",
    layout="wide",
)

st.title("🧬 SlayHealth Pathology Agent — Test Harness")
st.caption("Phase 1 Testing Interface | Antigravity IDE Dev Build")

# ─── Sidebar: Load Test Case ──────────────────────────────────────────────────
with st.sidebar:
    st.header("Test Case Selection")
    test_case = st.selectbox(
        "Choose fixture",
        options=["anjali_hypothyroid", "amit_asthenozoospermia", "Custom JSON"],
    )

    if test_case == "Custom JSON":
        raw_json = st.text_area("Paste PathologyInput JSON", height=400)
        payload = json.loads(raw_json) if raw_json else None
    else:
        payload = load_fixture(test_case)
        st.json(payload, expanded=False)

    run_btn = st.button("▶ Run Analysis", type="primary", use_container_width=True)

# ─── Main Panel ───────────────────────────────────────────────────────────────
if run_btn and payload:
    with st.spinner("Running 5 parallel sub-agents + domain aggregator..."):
        try:
            response = httpx.post(
                f"{API_BASE}/pathology/analyze",
                json={"patient_input": payload},
                timeout=60.0,
            )
            response.raise_for_status()
            result = response.json()
        except Exception as e:
            st.error(f"API Error: {e}")
            st.stop()

    # ─── Score Dashboard ───────────────────────────────────────────────────
    st.subheader("📊 Domain Score Overview")
    col1, col2, col3 = st.columns(3)

    wcds = result.get("domain_score", 0)
    col1.metric("Pathology WCDS", f"{wcds:.1f}/100",
                delta="↑ Optimal" if wcds >= 70 else "↓ Elevated Risk")

    sub_outputs = result.get("sub_agent_outputs", [])
    col2.metric("Sub-agents completed", f"{len(sub_outputs)}/5")
    col3.metric("Critical flags", len(result.get("critical_flags", [])),
                delta="⚠️ Requires attention" if result.get("critical_flags") else None)

    # ─── Radar Chart: Sub-Agent Scores ────────────────────────────────────
    if sub_outputs:
        st.subheader("🕸️ Sub-Agent Score Radar")
        agent_labels = [o["agent_id"].replace("PATH_", "") for o in sub_outputs]
        agent_scores = [o["domain_score"] for o in sub_outputs]
        agent_labels.append(agent_labels[0])  # Close the polygon
        agent_scores.append(agent_scores[0])

        fig = go.Figure(go.Scatterpolar(
            r=agent_scores, theta=agent_labels,
            fill="toself",
            line=dict(color="#00D4FF"),
            fillcolor="rgba(0, 212, 255, 0.15)",
        ))
        fig.update_layout(
            polar=dict(radialaxis=dict(range=[0, 100])),
            showlegend=False,
            paper_bgcolor="rgba(0,0,0,0)",
            height=400,
        )
        st.plotly_chart(fig, use_container_width=True)

    # ─── Domain Report Narrative ───────────────────────────────────────────
    domain_report = result.get("domain_report", {})
    if domain_report:
        st.subheader("📋 Domain Agent Synthesis")
        st.info(domain_report.get("domain_narrative", "No narrative generated"))
        st.markdown(f"**Clinical Hypothesis:** {domain_report.get('synthesis_hypothesis', 'N/A')}")

        if domain_report.get("priority_interventions"):
            st.subheader("🎯 Priority Interventions")
            for iv in domain_report["priority_interventions"]:
                urgency_color = {"IMMEDIATE": "🔴", "URGENT": "🟡", "ROUTINE": "🟢"}.get(iv["urgency"], "⚪")
                st.markdown(f"{urgency_color} **#{iv['rank']} — {iv['action']}**")
                st.caption(f"Rationale: {iv['rationale']}")

    # ─── Critical Flags ────────────────────────────────────────────────────
    if result.get("critical_flags"):
        st.subheader("⚠️ Critical Flags")
        for flag in result["critical_flags"]:
            with st.expander(f"🚨 {flag.get('parameter')} — {flag.get('urgency')}"):
                st.write(flag.get("message"))
                if flag.get("referral_required"):
                    st.warning("Clinician referral required")

    # ─── Raw Sub-Agent Outputs ─────────────────────────────────────────────
    with st.expander("🔍 Raw Sub-Agent Outputs (Debug)"):
        for output in sub_outputs:
            st.json(output)

    # ─── Execution Log ─────────────────────────────────────────────────────
    with st.expander("📜 Execution Log"):
        for entry in result.get("execution_log", []):
            st.text(entry)
        if result.get("errors"):
            st.error("Errors: " + str(result["errors"]))
```

---

