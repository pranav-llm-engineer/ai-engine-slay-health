import pymupdf
import structlog
from langchain_core.messages import SystemMessage, HumanMessage
from app.agents.llm_client import get_llm_client
from app.schemas.pathology_input import PathologyInput

logger = structlog.get_logger(__name__)

EXTRACTION_SYSTEM_PROMPT = """You are a medical data extraction specialist.
Your task is to extract pathology parameters from raw OCR/PDF text and map them STRICTLY 
to the provided JSON schema. 

CRITICAL RULES:
1. Do not hallucinate values if possible, BUT our schema is strictly typed. If a required value is entirely missing in the text, you MUST fill it with a safe default (e.g. 0.0 for floats, "N/A" for strings, False for booleans, or a standard reference midpoint) to ensure the JSON successfully validates!
2. Standardize units where necessary to match the schema.
3. Output ONLY valid JSON matching the exact schema. No markdown, no preambles."""

async def extract_pathology_data(pdf_bytes: bytes) -> PathologyInput:
    """Extracts raw text from PDF and structures it using DeepSeek."""
    
    # 1. Rip raw text using PyMuPDF
    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    raw_text = chr(12).join([page.get_text() for page in doc])
    doc.close()

    # 2. Extract using Gemini Flash
    llm = get_llm_client(temperature=0.0, model_override="google/gemini-2.5-flash")
    
    messages = [
        SystemMessage(content=EXTRACTION_SYSTEM_PROMPT),
        HumanMessage(content=f"EXTRACT DATA FROM THIS TEXT:\n\n{raw_text}")
    ]
    
    # LangChain's .with_structured_output forces the LLM to return the Pydantic model natively
    structured_llm = llm.with_structured_output(PathologyInput)
    
    log = logger.bind(model="gemini-2.5-flash")
    log.info("Starting PDF data extraction")
    
    try:
        parsed_data = await structured_llm.ainvoke(messages)
        log.info("PDF extraction successful")
        return parsed_data
    except Exception as e:
        log.error("PDF extraction failed", error=str(e))
        raise ValueError(f"Failed to parse PDF into required schema: {str(e)}")
