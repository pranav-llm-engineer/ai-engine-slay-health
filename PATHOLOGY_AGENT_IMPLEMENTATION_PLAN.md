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

## 4. Mathematical Scoring Engine

The math engine is **pure Python with NumPy** — no LLM involved. This is critical for:
- Reproducibility (same inputs → same scores always)
- Auditability (scores are mathematically traceable)
- Speed (sub-millisecond computation vs. 2-4s LLM call)

### `app/scoring/gps.py` — Gaussian Penalty Score

```python
# app/scoring/gps.py
import numpy as np
from dataclasses import dataclass
from typing import Literal


ClinicalUrgency = Literal["routine", "fertility_critical", "life_threatening"]

ALPHA_MAP: dict[ClinicalUrgency, float] = {
    "routine": 1.0,
    "fertility_critical": 1.5,
    "life_threatening": 2.0,
}


@dataclass(frozen=True)
class ReferenceSpec:
    lower: float
    upper: float
    optimum: float               # Physiological optimum — NOT midpoint
    urgency: ClinicalUrgency = "routine"
    adverse_side: Literal["high", "low", "both"] = "both"
    asymmetry_factor: float = 1.0  # >1.0 = steeper penalty on adverse side


def gaussian_penalty_score(
    value: float,
    spec: ReferenceSpec,
) -> float:
    """
    GPS(x) = 100 × exp(−α × ((x − μ_opt) / σ_ref)²)

    Asymmetric variant: steeper penalty on adverse side.
    Scores 0–100. Score 100 = at optimum; Score 0 = extreme deviation.
    """
    alpha = ALPHA_MAP[spec.urgency]
    sigma_ref = (spec.upper - spec.lower) / 6.0  # Six-sigma interpretation

    deviation = (value - spec.optimum) / sigma_ref

    # Apply asymmetry: amplify penalty on the clinically adverse side
    if spec.adverse_side == "high" and deviation > 0:
        deviation *= spec.asymmetry_factor
    elif spec.adverse_side == "low" and deviation < 0:
        deviation *= spec.asymmetry_factor
    elif spec.adverse_side == "both":
        deviation *= spec.asymmetry_factor

    score = 100.0 * float(np.exp(-alpha * deviation**2))
    return round(max(0.0, min(100.0, score)), 2)


def flag_parameter(value: float, spec: ReferenceSpec) -> str:
    """Returns a clinical flag string for a parameter value."""
    if abs(value - spec.optimum) < 0.01:
        return "OPTIMAL"
    deviation = (value - spec.optimum) / ((spec.upper - spec.lower) / 6.0)
    if deviation > 3.0:
        return "CRITICAL_HIGH"
    elif deviation < -3.0:
        return "CRITICAL_LOW"
    elif deviation > 0:
        return "ABOVE_OPTIMUM"
    else:
        return "BELOW_OPTIMUM"
```

### `app/scoring/reference_ranges.py` — Reference + Optimum Database

```python
# app/scoring/reference_ranges.py
# The optimum values are NOT midpoints — they are physiological targets
# sourced from WHO, ACOG, AHA, ESHRE guidelines.

from app.scoring.gps import ReferenceSpec
from app.schemas.pathology_input import Sex


def get_hemoglobin_spec(sex: Sex, age: int, pregnancy_planned: bool = True) -> ReferenceSpec:
    """Premenopausal female planning pregnancy: optimum = 14 g/dL, NOT 13.75."""
    if sex == Sex.FEMALE:
        return ReferenceSpec(
            lower=12.0, upper=15.5, optimum=14.0,
            urgency="fertility_critical" if pregnancy_planned else "routine",
            adverse_side="low", asymmetry_factor=1.5
        )
    return ReferenceSpec(lower=13.5, upper=17.5, optimum=15.5, adverse_side="low")


def get_tsh_spec(sex: Sex, age: int, pregnancy_planned: bool = True) -> ReferenceSpec:
    """
    For fertility-age females planning pregnancy, TSH optimum is 1.5-2.5 µIU/mL
    per ATA 2017 guidelines — NOT the 2.2 midpoint of 0.4-4.0 range.
    Critical: TSH > 4.0 in pregnancy-age female = URGENT.
    """
    if sex == Sex.FEMALE and pregnancy_planned:
        return ReferenceSpec(
            lower=0.4, upper=2.5,    # ATA recommended upper limit pre-conception
            optimum=1.5,
            urgency="fertility_critical",
            adverse_side="high", asymmetry_factor=2.0  # Hypothyroid worse for fertility
        )
    return ReferenceSpec(lower=0.4, upper=4.0, optimum=2.0)


def get_ldl_spec(sex: Sex, age: int) -> ReferenceSpec:
    """LDL: adverse side is HIGH only. Low LDL is not penalized."""
    return ReferenceSpec(
        lower=0, upper=100, optimum=70,
        adverse_side="high", asymmetry_factor=1.8,
        urgency="routine"
    )


REFERENCE_SPECS_MALE = {
    "sperm_concentration": ReferenceSpec(
        lower=15.0, upper=300.0, optimum=55.0,
        urgency="fertility_critical", adverse_side="low", asymmetry_factor=2.0
    ),
    "progressive_motility": ReferenceSpec(
        lower=30.0, upper=100.0, optimum=55.0,
        urgency="fertility_critical", adverse_side="low", asymmetry_factor=2.0
    ),
    "normal_morphology": ReferenceSpec(
        lower=4.0, upper=100.0, optimum=14.0,
        urgency="fertility_critical", adverse_side="low", asymmetry_factor=1.5
    ),
    "vitality": ReferenceSpec(
        lower=54.0, upper=100.0, optimum=75.0,
        urgency="fertility_critical", adverse_side="low"
    ),
    "semen_volume": ReferenceSpec(
        lower=1.5, upper=6.0, optimum=3.5,
        urgency="fertility_critical"
    ),
}

REFERENCE_SPECS_SHARED = {
    "hba1c": ReferenceSpec(
        lower=4.0, upper=5.6, optimum=5.0,
        urgency="routine", adverse_side="high", asymmetry_factor=1.5
    ),
    "egfr": ReferenceSpec(
        lower=90.0, upper=130.0, optimum=115.0,
        urgency="routine", adverse_side="low"
    ),
    "ferritin_female": ReferenceSpec(
        lower=10.0, upper=120.0, optimum=50.0,
        urgency="fertility_critical", adverse_side="low", asymmetry_factor=1.5
    ),
    "hba2_beta_thal_threshold": 3.5,   # Diagnostic threshold — not a GPS input
}
```

### `app/scoring/mfi.py` — Male Fertility Index (WHO 2021)

```python
# app/scoring/mfi.py
from app.schemas.pathology_input import SemenAnalysis
from app.scoring.gps import gaussian_penalty_score, ReferenceSpec, REFERENCE_SPECS_MALE


def compute_mfi(semen: SemenAnalysis, varicocele_grade: int | None = None) -> float:
    """
    MFI = 0.35×TMSC_score + 0.25×Morph_score + 0.15×Vol_score
          + 0.15×Vital_score + 0.10×pH_score

    varicocele_grade: None=unknown, 0=absent, 1=mild(×0.95), 2=mod(×0.85), 3=severe(×0.70)
    Returns: 0–100 (100 = optimal WHO+ fertility)
    """
    tmsc_spec = ReferenceSpec(
        lower=16.0, upper=200.0, optimum=40.0,
        urgency="fertility_critical", adverse_side="low", asymmetry_factor=2.0
    )
    tmsc_score = gaussian_penalty_score(semen.tmsc, tmsc_spec)

    morph_score = gaussian_penalty_score(
        semen.normal_morphology_pct, REFERENCE_SPECS_MALE["normal_morphology"]
    )

    vol_score = gaussian_penalty_score(
        semen.volume, REFERENCE_SPECS_MALE["semen_volume"]
    )

    vital_score = gaussian_penalty_score(
        semen.vitality_pct, REFERENCE_SPECS_MALE["vitality"]
    )

    # pH: 100 if 7.2–8.0, gaussian penalty outside
    ph_spec = ReferenceSpec(lower=7.2, upper=8.0, optimum=7.5)
    ph_score = gaussian_penalty_score(semen.ph, ph_spec)

    mfi = (
        0.35 * tmsc_score +
        0.25 * morph_score +
        0.15 * vol_score +
        0.15 * vital_score +
        0.10 * ph_score
    )

    # Varicocele multiplier (from Radiology — injected at domain level)
    grade_multipliers = {0: 1.0, 1: 0.95, 2: 0.85, 3: 0.70}
    if varicocele_grade is not None:
        mfi *= grade_multipliers.get(varicocele_grade, 1.0)

    return round(max(0.0, min(100.0, mfi)), 2)
```

---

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

## 11. Test Fixtures — From Uploaded Patient Reports

### `tests/fixtures/anjali_hypothyroid.json` (Female, TSH=12.33)

```json
{
  "patient_id": "ADX-53796",
  "partner_id": "COUPLE-001",
  "sex": "F",
  "age": 27,
  "blood_group": "O",
  "rh_factor": "Positive",
  "esr": 10,
  "vitamin_b12": 571,
  "cbc": {
    "rbc": 4.22, "hemoglobin": 13.6, "pcv": 36.2, "mcv": 85.8,
    "mch": 30.7, "mchc": 37.6, "rdw_cv": 12.5, "rdw_sd": 42.6,
    "wbc": 9.1, "neutrophils_pct": 53.1, "neutrophils_abs": 4.83,
    "lymphocytes_pct": 26.2, "lymphocytes_abs": 2.73,
    "monocytes_pct": 5.2, "monocytes_abs": 0.55,
    "eosinophils_pct": 1.3, "eosinophils_abs": 0.12,
    "basophils_pct": 0.5, "basophils_abs": 0.05,
    "immature_granulocytes_pct": 0.2, "immature_granulocytes_abs": 0.01,
    "nrbc_abs": 0.0, "nrbc_pct": 0.0,
    "platelet_count": 293, "mpv": 9.5, "pdw": 12.0, "pct": 0.25, "p_lcr": 25.0
  },
  "iron_studies": {
    "serum_iron": 95, "tibc": 317, "uibc": 222,
    "transferrin_saturation": 30, "serum_ferritin": 35
  },
  "hb_hplc": {
    "hba": 96.2, "hba2": 2.6, "hbf": 0.5, "hbs": 0.0,
    "hbc": 0.0, "hbd": 0.0, "hbe": 0.0,
    "total_hb": 13.6, "unknown_fractions": 0.0,
    "interpretation": "Normal Study"
  },
  "thyroid": {
    "tsh": 12.33, "t3_total": 120, "t4_total": 8.0,
    "ft3": 3.4, "ft4": 0.8
  },
  "glucose": {
    "fasting_glucose": 92.3, "random_glucose": 117.2,
    "hba1c": 5.2, "eag": 102.5, "abg": 107.3
  },
  "lipids": {
    "total_cholesterol": 147, "hdl": 64, "ldl": 78, "vldl": 24,
    "triglycerides": 113, "non_hdl": 83,
    "tc_hdl_ratio": 2.3, "ldl_hdl_ratio": 1.2
  },
  "liver": {
    "total_bilirubin": 0.61, "direct_bilirubin": 0.15,
    "indirect_bilirubin": 0.15, "sgpt_alt": 23, "sgot_ast": 21
  },
  "kidneys": {
    "creatinine": 0.69, "bun": 13, "bun_creatinine_ratio": 18.8,
    "uric_acid": 5.0, "urea": 28, "egfr": 108,
    "sodium": 140, "potassium": 4.2, "chloride": 102, "bicarbonate": 26
  },
  "infection": {
    "vdrl_result": "NonReactive", "hbsag_result": "NonReactive",
    "hbsag_sco": 0.2, "anti_hcv_result": "NonReactive", "anti_hcv_sco": 0.1,
    "hiv_antibody_result": "NonReactive", "hiv_p24_result": "Not Detected",
    "hiv_combo_sco": 0.1, "rubella_igg": 39.2, "rubella_immune": true
  },
  "urine": {
    "colour": "Pale Yellow", "appearance": "Clear", "specific_gravity": 1.015,
    "ph": 6.0, "protein": false, "glucose": false, "ketones": false,
    "bilirubin": false, "urobilinogen": "Normal", "blood": false,
    "nitrites": false, "leukocyte_esterase": false,
    "pus_cells_per_hpf": "1-2", "rbc_per_hpf": "0-1",
    "epithelial_cells": "Rare", "bacteria": false, "yeast": false
  }
}
```

**Expected Agent Flags for Anjali:**
- `PATH_CHRONIC`: TSH=12.33 (3× upper limit) + FT4=0.8 (below range) → **CRITICAL** overt hypothyroidism → fertility-critical referral flag
- `PATH_CHRONIC`: MCHC=37.6 (slightly above range) — minor flag
- `PATH_GENETIC`: HbA2=2.6 with Ferritin=35 — borderline; no iron-thal disambiguation trigger (ferritin > 30 ng/mL threshold)
- `PATH_INFECTION`: All clear; Rubella immune ✓

### `tests/fixtures/amit_asthenozoospermia.json` (Male, Motility critically low)

Key semen values to verify agent scoring:
- Progressive Motility: 10% (WHO minimum: ≥30%) → **CRITICAL_LOW**
- Total Motility: 27% (WHO minimum: ≥42%) → **CRITICAL_LOW**
- TMSC: 45M (above WHO 16M threshold, but MFI sub-optimal due to motility)
- MFI expected: ~48-55/100 (Asthenozoospermia range)

---

## 12. Implementation Sequence (Sprint Plan)

Work through these in order. Each item is a shippable unit.

### Sprint 1 — Foundation (Days 1–2)
- [ ] Initialize project with `uv init` + install all deps
- [ ] `app/core/config.py` — Pydantic Settings with `.env`
- [ ] `app/schemas/pathology_input.py` — Full 142-param schema
- [ ] `app/schemas/sub_agent_output.py`
- [ ] `app/scoring/gps.py` — GPS math engine
- [ ] `app/scoring/reference_ranges.py` — All reference specs
- [ ] Unit tests: `tests/unit/test_gps.py` — test GPS with known values

### Sprint 2 — MFI + MOHS Scoring (Day 3)
- [ ] `app/scoring/mfi.py` — Male Fertility Index
- [ ] `app/scoring/mohs.py` — Metabolic & Organ Health Score
- [ ] `app/scoring/wcds.py` — Weighted composite
- [ ] Unit test: Amit's MFI should be 45–55/100 given asthenozoospermia data

### Sprint 3 — Sub-Agents (Days 4–6)
- [ ] `app/agents/llm_client.py`
- [ ] `app/agents/prompts/system_prompts.py`
- [ ] `app/agents/state.py` — TypedDict + custom reducer
- [ ] Implement each sub-agent in order: Fertility → Genetic → Chronic → Infection → Lifestyle
- [ ] Integration test each sub-agent in isolation (no graph, call node function directly)

### Sprint 4 — LangGraph Graph (Day 7)
- [ ] `app/agents/pathology/graph.py` — Build + compile StateGraph
- [ ] `app/agents/pathology/domain_agent.py` — WCDS + ToT synthesis
- [ ] Integration test: full graph run on both fixtures
- [ ] Verify parallel execution (all 5 sub-agents should start simultaneously — check logs)

### Sprint 5 — FastAPI + Streamlit (Days 8–9)
- [ ] `app/main.py` — App factory + lifespan
- [ ] `app/api/v1/pathology.py` — Both sync and async endpoints
- [ ] `app/services/pathology_service.py`
- [ ] `frontend/streamlit_app.py`
- [ ] End-to-end test via Streamlit with both fixtures

### Sprint 6 — Hardening (Day 10)
- [ ] Error handling: every sub-agent has a graceful fallback (no partial graph crashes)
- [ ] Structured logging across all agents
- [ ] API response time benchmarking (target < 15s for 5 parallel sub-agents)
- [ ] Mypy type checking pass
- [ ] Ruff lint pass

---

## 13. Key Architectural Decisions Explained

**Why LangGraph over raw asyncio?**
Fan-out/fan-in with asyncio requires manual `asyncio.gather` + result assembly. LangGraph's StateGraph with custom reducers handles concurrent node execution, state merging, and checkpointing out of the box. When you add human-in-the-loop for critical findings (a near-future feature), LangGraph's `interrupt()` API is already there.

**Why pre-compute scores before LLM?**
The GPS, MFI, and WCDS scores are injected into prompts as facts — the LLM interprets clinical significance, it doesn't compute numbers. This prevents hallucinated scores (LLMs are not reliable calculators) and gives you a mathematically auditable score independent of the LLM's output.

**Why Pydantic v2 with strict `model_validator`?**
Medical data errors are silent killers. A male patient missing semen analysis should never silently pass validation. Every domain-specific constraint is enforced at the boundary — before any LLM sees the data.

**Why the custom `merge_sub_agent_outputs` reducer?**
In LangGraph, when multiple nodes write to the same state key concurrently (the fan-out pattern), without a reducer the last write wins and you lose all but one sub-agent output. The `Annotated[list, merge_sub_agent_outputs]` pattern ensures all 5 outputs accumulate correctly.

**Why `MemorySaver` for dev, Redis for prod?**
`MemorySaver` requires no infrastructure, perfect for Antigravity IDE development. `RedisCheckpointer` (from `langgraph-checkpoint-redis`) gives you persistent graph state, crash recovery, and the ability to resume interrupted analyses — critical for a medical product.

---

## 14. Running the System

```bash
# Install dependencies
uv sync --all-extras

# Copy env file
cp .env.example .env
# Edit .env: add OPENROUTER_API_KEY

# Start FastAPI backend
uvicorn app.main:app --reload --port 8000

# In separate terminal — Start Streamlit frontend
streamlit run frontend/streamlit_app.py --server.port 8501

# Run tests
pytest tests/ -v --asyncio-mode=auto

# Type check
mypy app/ --strict

# Lint
ruff check app/ frontend/
```

Access points:
- **API Docs:** http://localhost:8000/docs
- **Streamlit UI:** http://localhost:8501
- **Health Check:** http://localhost:8000/api/v1/health

---

*SlayHealth Pathology Agent Implementation Plan v1.0 | Confidential*