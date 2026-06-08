from __future__ import annotations
import uuid
from fastapi import APIRouter, HTTPException, BackgroundTasks
from fastapi.responses import JSONResponse
import structlog
from pydantic import BaseModel

from app.schemas.api_models import AnalyzePathologyRequest, AnalyzePathologyResponse
from app.schemas.pathology_input import PathologyInput
from app.services.pathology_service import PathologyService
from app.services.report_store import get_report_store
from app.agents.pathology.couple_agent import run_couple_aggregator

router = APIRouter()
logger = structlog.get_logger(__name__)

class CoupleAnalyzeRequest(BaseModel):
    partner_1: PathologyInput
    partner_2: PathologyInput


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


@router.post("/couple_analyze")
async def analyze_couple(request: CoupleAnalyzeRequest):
    """Run analysis for both partners and combine the results."""
    report_id_1 = str(uuid.uuid4())
    report_id_2 = str(uuid.uuid4())
    
    service = PathologyService()
    try:
        # We could run these concurrently with asyncio.gather
        import asyncio
        res_1, res_2 = await asyncio.gather(
            service.run_analysis(request.partner_1, report_id_1),
            service.run_analysis(request.partner_2, report_id_2)
        )
        
        couple_result = await run_couple_aggregator(res_1, res_2)
        
        return {
            "partner_1_report": res_1,
            "partner_2_report": res_2,
            "couple_synthesis": couple_result
        }
    except Exception as e:
        logger.error("Couple analysis failed", error=str(e))
        raise HTTPException(status_code=500, detail=f"Couple analysis failed: {str(e)}")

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
        try:
            result = await service.run_analysis(
                patient_input=request.patient_input,
                report_id=report_id,
            )
            store.set_completed(report_id, result)
        except Exception as e:
            store.set_completed(report_id, {"error": str(e)})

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
