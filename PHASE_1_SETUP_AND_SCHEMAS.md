# SlayHealth — Pathology Agent: World-Class Implementation Plan

> **Scope:** Pathology Domain Agent + 5 Specialist Sub-Agents  
> **Stack:** Python 3.11 · FastAPI · LangGraph · OpenRouter · Streamlit  
> **IDE:** Antigravity IDE  
> **Target Report Time:** < 25 seconds end-to-end

---

## 0. MCP Setup — LangGraph Docs in Antigravity IDE

Before writing a single line of code, wire the LangGraph documentation MCP server into Antigravity. This gives you instant, in-IDE access to LangGraph's latest API as you code.

### Step 1 — Open MCP Configuration

In Antigravity IDE, open the Command Palette (`Cmd+Shift+P` / `Ctrl+Shift+P`) and search for:

```
MCP: Open Configuration File
```

This opens your MCP config JSON (usually at `~/.antigravity/mcp_servers.json` or inside `.antigravity/config/mcp.json` in your workspace root).

### Step 2 — Add the LangGraph Docs Server

```json
{
  "mcpServers": {
    "docs-langchain": {
      "serverUrl": "https://docs.langchain.com/mcp"
    }
  }
}
```

Save the file. Antigravity will hot-reload MCP connections — no restart needed.

### Step 3 — Verify Connection

In Antigravity's AI chat panel, type:

```
@docs-langchain How do I create a parallel fan-out node in LangGraph?
```

You should see the LangGraph docs MCP respond with live documentation. This is your engineering co-pilot for the entire build.

### Why This Matters

LangGraph evolves fast. The `Send` API, `Command` returns, `interrupt()` for human-in-the-loop, and `Pregel` checkpointer APIs have all changed significantly across versions. Having the live docs wired into your IDE prevents you from coding against stale patterns.

---

## 1. Project Structure

```
slayhealth/
├── pyproject.toml                    # uv / poetry managed
├── .env.example
├── README.md
│
├── app/                              # FastAPI application root
│   ├── main.py                       # App factory + lifespan
│   ├── api/
│   │   ├── __init__.py
│   │   ├── v1/
│   │   │   ├── pathology.py          # Pathology domain endpoints
│   │   │   ├── health.py             # Health check endpoints
│   │   │   └── reports.py            # Report retrieval endpoints
│   │   │   └── ingestion.py          # Ingestion endpoints
│   │   └── deps.py                   # FastAPI dependency injection
│   ├── core/
│   │   ├── config.py                 # Pydantic Settings (env vars)
│   │   ├── logging.py                # Structured logging (structlog)
│   │   └── exceptions.py             # Domain-specific exceptions
│   │
│   ├── schemas/                      # Pydantic v2 data contracts
│   │   ├── __init__.py
│   │   ├── patient.py                # PatientProfile, Demographics
│   │   ├── pathology_input.py        # All 34 test / 142 param schemas
│   │   ├── sub_agent_output.py       # Per sub-agent output schema
│   │   ├── domain_report.py          # PathologyDomainReport schema
│   │   └── api_models.py             # Request/Response models
│   │
│   ├── scoring/                      # Pure mathematical engine (NO LLM)
│   │   ├── __init__.py
│   │   ├── gps.py                    # Gaussian Penalty Score
│   │   ├── mfi.py                    # Male Fertility Index (WHO 2021)
│   │   ├── mohs.py                   # Metabolic & Organ Health Score
│   │   ├── hvrs.py                   # Haemoglobin Variant Risk Score
│   │   ├── idri.py                   # Infectious Disease Risk Index
│   │   ├── blri.py                   # Biochemical Lifestyle Risk Index
│   │   ├── wcds.py                   # Weighted Composite Domain Score
│   │   └── reference_ranges.py       # Reference range + optimum DB
│   │
│   ├── agents/
│   │   ├── __init__.py
│   │   ├── state.py                  # LangGraph TypedDict state
│   │   ├── pathology/
│   │   │   ├── __init__.py
│   │   │   ├── graph.py              # PathologyGraph (LangGraph StateGraph)
│   │   │   ├── sub_agents/
│   │   │   │   ├── __init__.py
│   │   │   │   ├── genetic.py        # PathologyGeneticSubAgent
│   │   │   │   ├── fertility.py      # PathologyFertilitySubAgent
│   │   │   │   ├── chronic_health.py # PathologyChronicHealthSubAgent
│   │   │   │   ├── infection.py      # PathologyInfectionSubAgent
│   │   │   │   └── lifestyle.py      # PathologyLifestyleSubAgent
│   │   │   └── domain_agent.py       # PathologyDomainAggregator
│   │   ├── prompts/
│   │   │   ├── __init__.py
│   │   │   ├── system_prompts.py     # Layer 1: identity + hard constraints
│   │   │   ├── knowledge_injection.py # Layer 2: RAG context templates
│   │   │   └── cot_instructions.py   # Layer 4: Chain-of-Thought directives
│   │   └── llm_client.py             # OpenRouter client wrapper
│   │
│   ├── services/
│   │   ├── __init__.py
│   │   ├── pathology_service.py      # Orchestrates graph execution
│   │   └── report_store.py           # In-memory / Redis report cache
│   │
│   └── utils/
│       ├── unit_converter.py         # g/L→g/dL, nmol/L→ng/mL etc.
│       └── pdf_parser.py             # PDF lab report ingestion
│
├── frontend/
│   └── streamlit_app.py              # Streamlit test UI
│
└── tests/
    ├── conftest.py
    ├── fixtures/
    │   ├── anjali_hypothyroid.json   # Female test case (from PDFs)
    │   └── amit_asthenozoospermia.json # Male test case (from PDFs)
    ├── unit/
    │   ├── test_gps.py
    │   ├── test_mfi.py
    │   └── test_reference_ranges.py
    └── integration/
        ├── test_pathology_graph.py
        └── test_api_endpoints.py
```

---

## 2. Environment & Dependencies

### `pyproject.toml`

```toml
[project]
name = "slayhealth-pathology-agent"
version = "0.1.0"
requires-python = ">=3.11"

dependencies = [
    # Web framework
    "fastapi>=0.115.0",
    "uvicorn[standard]>=0.30.0",
    "python-multipart>=0.0.9",

    # Agentic orchestration — THE core dependency
    "langgraph>=0.2.50",
    "langchain>=0.3.0",
    "langchain-openai>=0.2.0",   # Used for OpenRouter via base_url override

    # Data validation
    "pydantic>=2.8.0",
    "pydantic-settings>=2.4.0",

    # Async HTTP
    "httpx>=0.27.0",

    # Utilities
    "structlog>=24.0.0",         # Structured logging
    "python-dotenv>=1.0.0",
    "numpy>=2.0.0",              # GPS math (exp, arrays)
    "rich>=13.0.0",              # Dev console output
    "pymupdf>=1.24.0",           # Fast PDF text extraction
]

[project.optional-dependencies]
dev = [
    "pytest>=8.0.0",
    "pytest-asyncio>=0.24.0",
    "pytest-cov>=5.0.0",
    "httpx>=0.27.0",             # TestClient
    "streamlit>=1.38.0",
    "plotly>=5.24.0",            # Score visualizations in Streamlit
    "ruff>=0.6.0",
    "mypy>=1.11.0",
]
```

### `.env.example`

```bash
# OpenRouter
OPENROUTER_API_KEY=sk-or-v1-...
OPENROUTER_BASE_URL=https://openrouter.ai/api/v1
PATHOLOGY_MODEL=meta-llama/llama-3.3-70b-instruct

# Application
APP_ENV=development
LOG_LEVEL=DEBUG
REPORT_CACHE_TTL_SECONDS=3600

# LangGraph Checkpointing (use MemorySaver for dev, Redis for prod)
LANGGRAPH_CHECKPOINTER=memory   # memory | redis
REDIS_URL=redis://localhost:6379/0
```

---

## 3. Core Pydantic Schemas

### `app/schemas/pathology_input.py` — All 142 Pathology Parameters

This is the source-of-truth contract. Every sub-agent works off these typed inputs.

```python
# app/schemas/pathology_input.py
from __future__ import annotations
from pydantic import BaseModel, Field, model_validator
from typing import Literal, Optional
from enum import Enum


class Sex(str, Enum):
    MALE = "M"
    FEMALE = "F"


class BloodGroup(str, Enum):
    A = "A"; B = "B"; AB = "AB"; O = "O"


class RhFactor(str, Enum):
    POSITIVE = "Positive"
    NEGATIVE = "Negative"


class ReactiveStatus(str, Enum):
    REACTIVE = "Reactive"
    NON_REACTIVE = "NonReactive"


class DetectedStatus(str, Enum):
    DETECTED = "Detected"
    NOT_DETECTED = "Not Detected"


# ─── CBC / Hemogram ───────────────────────────────────────────────────────────
class CBC(BaseModel):
    rbc: float = Field(..., description="mill/µL", ge=0)
    hemoglobin: float = Field(..., description="g/dL", ge=0)
    pcv: float = Field(..., description="%", ge=0, le=100)
    mcv: float = Field(..., description="fL", ge=0)
    mch: float = Field(..., description="pg", ge=0)
    mchc: float = Field(..., description="g/dL", ge=0)
    rdw_cv: float = Field(..., description="%", ge=0)
    rdw_sd: float = Field(..., description="fL", ge=0)
    wbc: float = Field(..., description="thou/µL", ge=0)
    neutrophils_pct: float = Field(..., ge=0, le=100)
    neutrophils_abs: float = Field(..., ge=0)
    lymphocytes_pct: float = Field(..., ge=0, le=100)
    lymphocytes_abs: float = Field(..., ge=0)
    monocytes_pct: float = Field(..., ge=0, le=100)
    monocytes_abs: float = Field(..., ge=0)
    eosinophils_pct: float = Field(..., ge=0, le=100)
    eosinophils_abs: float = Field(..., ge=0)
    basophils_pct: float = Field(..., ge=0, le=100)
    basophils_abs: float = Field(..., ge=0)
    immature_granulocytes_pct: float = Field(..., ge=0)
    immature_granulocytes_abs: float = Field(..., ge=0)
    nrbc_abs: float = Field(0.0, ge=0)
    nrbc_pct: float = Field(0.0, ge=0)
    platelet_count: float = Field(..., description="thou/µL", ge=0)
    mpv: float = Field(..., description="fL", ge=0)
    pdw: float = Field(..., description="fL", ge=0)
    pct: float = Field(..., description="%", ge=0)
    p_lcr: float = Field(..., description="%", ge=0, le=100)


# ─── Iron Studies ─────────────────────────────────────────────────────────────
class IronStudies(BaseModel):
    serum_iron: float = Field(..., description="µg/dL", ge=0)
    tibc: float = Field(..., description="µg/dL", ge=0)
    uibc: float = Field(..., description="µg/dL", ge=0)
    transferrin_saturation: float = Field(..., description="%", ge=0, le=100)
    serum_ferritin: float = Field(..., description="ng/mL", ge=0)


# ─── Haemoglobin HPLC ─────────────────────────────────────────────────────────
class HbHPLC(BaseModel):
    hba: float = Field(..., description="%", ge=0, le=100)
    hba2: float = Field(..., description="%", ge=0, le=100)
    hbf: float = Field(..., description="%", ge=0, le=100)
    hbs: float = Field(0.0, description="%", ge=0, le=100)
    hbc: float = Field(0.0, description="%", ge=0, le=100)
    hbd: float = Field(0.0, description="%", ge=0, le=100)
    hbe: float = Field(0.0, description="%", ge=0, le=100)
    total_hb: float = Field(..., description="g/dL", ge=0)
    unknown_fractions: float = Field(0.0, ge=0)
    interpretation: str = Field(..., description="Lab's qualitative diagnosis")

    @model_validator(mode="after")
    def check_hba2_iron_interaction(self) -> "HbHPLC":
        # Flag for downstream agent: iron deficiency may mask thalassaemia
        self._possible_masked_thal = False
        return self


# ─── Thyroid Panel ────────────────────────────────────────────────────────────
class ThyroidPanel(BaseModel):
    tsh: float = Field(..., description="µIU/mL", ge=0)
    t3_total: float = Field(..., description="ng/dL", ge=0)
    t4_total: float = Field(..., description="µg/dL", ge=0)
    ft3: float = Field(..., description="pg/mL", ge=0)
    ft4: float = Field(..., description="ng/dL", ge=0)


# ─── Metabolic Panel ──────────────────────────────────────────────────────────
class GlucosePanel(BaseModel):
    fasting_glucose: float = Field(..., description="mg/dL", ge=0)
    random_glucose: float = Field(..., description="mg/dL", ge=0)
    hba1c: float = Field(..., description="%", ge=0)
    eag: float = Field(..., description="mg/dL", ge=0)
    abg: float = Field(..., description="mg/dL", ge=0)


class LipidProfile(BaseModel):
    total_cholesterol: float = Field(..., description="mg/dL", ge=0)
    hdl: float = Field(..., description="mg/dL", ge=0)
    ldl: float = Field(..., description="mg/dL", ge=0)
    vldl: float = Field(..., description="mg/dL", ge=0)
    triglycerides: float = Field(..., description="mg/dL", ge=0)
    non_hdl: float = Field(..., description="mg/dL", ge=0)
    tc_hdl_ratio: float = Field(..., ge=0)
    ldl_hdl_ratio: float = Field(..., ge=0)


class LiverPanel(BaseModel):
    total_bilirubin: float = Field(..., description="mg/dL", ge=0)
    direct_bilirubin: float = Field(..., description="mg/dL", ge=0)
    indirect_bilirubin: float = Field(..., description="mg/dL", ge=0)
    sgpt_alt: float = Field(..., description="U/L", ge=0)
    sgot_ast: float = Field(..., description="U/L", ge=0)


class KidneyPanel(BaseModel):
    creatinine: float = Field(..., description="mg/dL", ge=0)
    bun: float = Field(..., description="mg/dL", ge=0)
    bun_creatinine_ratio: float = Field(..., ge=0)
    uric_acid: float = Field(..., description="mg/dL", ge=0)
    urea: float = Field(..., description="mg/dL", ge=0)
    egfr: float = Field(..., description="mL/min/1.73m²", ge=0)
    sodium: float = Field(..., description="mEq/L", ge=0)
    potassium: float = Field(..., description="mEq/L", ge=0)
    chloride: float = Field(..., description="mEq/L", ge=0)
    bicarbonate: float = Field(..., description="mEq/L", ge=0)


# ─── Infection Panel ──────────────────────────────────────────────────────────
class InfectionPanel(BaseModel):
    vdrl_result: ReactiveStatus
    hbsag_result: ReactiveStatus
    hbsag_sco: float = Field(..., description="S/CO ratio", ge=0)
    anti_hcv_result: ReactiveStatus
    anti_hcv_sco: float = Field(..., description="S/CO ratio", ge=0)
    hiv_antibody_result: ReactiveStatus
    hiv_p24_result: DetectedStatus
    hiv_combo_sco: float = Field(..., description="S/CO ratio", ge=0)
    rubella_igg: Optional[float] = Field(None, description="IU/mL — females only")
    rubella_immune: Optional[bool] = Field(None)


# ─── Semen Analysis (Male Only) ───────────────────────────────────────────────
class SemenAnalysis(BaseModel):
    volume: float = Field(..., description="mL", ge=0)
    ph: float = Field(..., description="pH", ge=0)
    viscosity: str = Field(..., description="Normal/Increased/Decreased")
    liquefaction_time: float = Field(..., description="minutes", ge=0)
    sperm_concentration: float = Field(..., description="mill/mL", ge=0)
    total_sperm_count: float = Field(..., description="mill/ejaculate", ge=0)
    total_motility_pct: float = Field(..., description="%", ge=0, le=100)
    progressive_motility_pct: float = Field(..., description="%", ge=0, le=100)
    non_progressive_motility_pct: float = Field(..., description="%", ge=0, le=100)
    immotility_pct: float = Field(..., description="%", ge=0, le=100)
    tmsc: float = Field(..., description="million total motile sperm count", ge=0)
    normal_morphology_pct: float = Field(..., description="% — Kruger strict", ge=0, le=100)
    head_defects_pct: float = Field(..., ge=0, le=100)
    midpiece_defects_pct: float = Field(..., ge=0, le=100)
    tail_defects_pct: float = Field(..., ge=0, le=100)
    vitality_pct: float = Field(..., description="%", ge=0, le=100)
    leucocytes_per_hpf: str = Field(..., description="e.g. '0-2', '1-2'")
    round_cells: float = Field(..., description="mill/mL", ge=0)
    agglutination: bool = Field(False)
    interpretation: str = Field(..., description="Lab's qualitative prognosis")


# ─── Urine Routine ────────────────────────────────────────────────────────────
class UrineRoutine(BaseModel):
    colour: str
    appearance: str
    specific_gravity: float
    ph: float
    protein: bool = False
    glucose: bool = False
    ketones: bool = False
    bilirubin: bool = False
    urobilinogen: str = "Normal"
    blood: bool = False
    nitrites: bool = False
    leukocyte_esterase: bool = False
    pus_cells_per_hpf: str
    rbc_per_hpf: str
    epithelial_cells: str
    bacteria: bool = False
    yeast: bool = False


# ─── Top-Level Input Container ────────────────────────────────────────────────
class PathologyInput(BaseModel):
    """Complete pathology input for one patient."""
    patient_id: str
    partner_id: str                   # couples are linked by this ID
    sex: Sex
    age: int = Field(..., ge=0, le=120)
    blood_group: BloodGroup
    rh_factor: RhFactor
    esr: float = Field(..., description="mm/hr", ge=0)
    vitamin_b12: float = Field(..., description="pg/mL", ge=0)

    cbc: CBC
    iron_studies: IronStudies
    hb_hplc: HbHPLC
    thyroid: ThyroidPanel
    glucose: GlucosePanel
    lipids: LipidProfile
    liver: LiverPanel
    kidneys: KidneyPanel
    infection: InfectionPanel
    urine: UrineRoutine
    semen: Optional[SemenAnalysis] = None   # Required for males

    @model_validator(mode="after")
    def validate_sex_specific_fields(self) -> "PathologyInput":
        if self.sex == Sex.MALE and self.semen is None:
            raise ValueError("Semen analysis is required for male patients")
        if self.sex == Sex.FEMALE and self.infection.rubella_igg is None:
            raise ValueError("Rubella IgG is required for female patients")
        return self
```

### `app/utils/pdf_parser.py`

```python 
# app/utils/pdf_parser.py
import pymupdf
import structlog
from langchain_core.messages import SystemMessage, HumanMessage
from app.agents.llm_client import get_llm_client
from app.schemas.pathology_input import PathologyInput

logger = structlog.get_logger(__name__)

EXTRACTION_SYSTEM_PROMPT = """You are a medical data extraction specialist.
Your task is to extract pathology parameters from raw OCR/PDF text and map them STRICTLY 
to the provided JSON schema. 

RULES:
1. Do not hallucinate values. If a value is missing in the text, omit it (unless it is a required field with a default).
2. Standardize units where necessary to match the schema.
3. Output ONLY valid JSON matching the exact schema. No markdown, no preambles."""

async def extract_pathology_data(pdf_bytes: bytes) -> PathologyInput:
    """Extracts raw text from PDF and structures it using DeepSeek."""
    
    # 1. Rip raw text using PyMuPDF
    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    raw_text = chr(12).join([page.get_text() for page in doc])
    doc.close()

    # 2. Extract using DeepSeek-v4-flash
    llm = get_llm_client(temperature=0.0, model_override="deepseek/deepseek-v4-flash")
    
    messages = [
        SystemMessage(content=EXTRACTION_SYSTEM_PROMPT),
        HumanMessage(content=f"EXTRACT DATA FROM THIS TEXT:\n\n{raw_text}")
    ]
    
    # LangChain's .with_structured_output forces the LLM to return the Pydantic model natively
    structured_llm = llm.with_structured_output(PathologyInput)
    
    log = logger.bind(model="deepseek-v4-flash")
    log.info("Starting PDF data extraction")
    
    try:
        parsed_data = await structured_llm.ainvoke(messages)
        log.info("PDF extraction successful")
        return parsed_data
    except Exception as e:
        log.error("PDF extraction failed", error=str(e))
        raise ValueError(f"Failed to parse PDF into required schema: {str(e)}")
```

### `app/api/v1/ingestion.py`

```python
# app/api/v1/ingestion.py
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
```

### `app/schemas/sub_agent_output.py`

```python
# app/schemas/sub_agent_output.py
from pydantic import BaseModel, Field
from typing import Literal, Any
from enum import Enum


class RiskTier(str, Enum):
    CRITICAL = "CRITICAL"        # Immediate medical attention required
    HIGH = "HIGH"                # Significant risk, urgent referral
    MODERATE = "MODERATE"        # Elevated risk, monitoring needed
    LOW = "LOW"                  # Minor concerns, routine follow-up
    NORMAL = "NORMAL"            # Within optimal range


class CriticalFlag(BaseModel):
    parameter: str
    value: Any
    message: str
    urgency: Literal["IMMEDIATE", "URGENT", "ROUTINE"]
    referral_required: bool = True


class ParameterScore(BaseModel):
    param: str
    raw_value: Any
    unit: str
    gps_score: float = Field(..., ge=0, le=100)
    flag: Literal["OPTIMAL", "ABOVE_OPTIMUM", "BELOW_OPTIMUM", "CRITICAL_HIGH", "CRITICAL_LOW"]
    clinical_note: str


class SubAgentOutput(BaseModel):
    """Universal output schema for all 5 pathology sub-agents."""
    agent_id: str                # e.g. "PATH_GENETIC", "PATH_FERTILITY"
    patient_id: str
    domain_score: float = Field(..., ge=0, le=100)
    risk_tier: RiskTier
    parameter_scores: list[ParameterScore]
    critical_flags: list[CriticalFlag]
    cross_parameter_patterns: list[str]  # e.g. ["Iron-Thalassaemia disambiguation triggered"]
    narrative_summary: str       # 3-5 sentence plain-English summary
    intervention_list: list[str] # Prioritized action items
    requires_domain_interaction: list[str]  # Which other sub-agents to cross-ref
    metadata: dict = Field(default_factory=dict)
```

---

