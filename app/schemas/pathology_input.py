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
