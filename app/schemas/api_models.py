from pydantic import BaseModel
from typing import Dict, Any, Optional
from app.schemas.pathology_input import PathologyInput

class AnalyzePathologyRequest(BaseModel):
    patient_input: PathologyInput

class AnalyzePathologyResponse(BaseModel):
    report_id: str
    status: str
    domain_report: Dict[str, Any]
