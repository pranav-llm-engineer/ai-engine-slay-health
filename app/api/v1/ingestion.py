from fastapi import APIRouter, UploadFile, File, HTTPException
import structlog
from app.schemas.pathology_input import PathologyInput
from app.utils.pdf_parser import extract_pathology_data

router = APIRouter()
logger = structlog.get_logger(__name__)

@router.post("/extract", response_model=PathologyInput)
async def upload_and_extract_pdf(file: UploadFile = File(...)) -> PathologyInput:
    """
    Accepts a PDF lab report, extracts text, and uses DeepSeek to map 
    the unstructured data into the strict PathologyInput schema.
    """
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")
        
    log = logger.bind(filename=file.filename)
    log.info("Received PDF for extraction")
    
    try:
        content = await file.read()
        extracted_data = await extract_pathology_data(content)
        return extracted_data
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        log.error("Unhandled extraction error", error=str(e))
        raise HTTPException(status_code=500, detail="Internal server error during extraction")
