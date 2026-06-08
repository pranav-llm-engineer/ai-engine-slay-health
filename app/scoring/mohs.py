from app.schemas.pathology_input import PathologyInput
from app.scoring.gps import gaussian_penalty_score, ReferenceSpec
from app.scoring.reference_ranges import get_tsh_spec, REFERENCE_SPECS_SHARED

def compute_mohs(patient: PathologyInput) -> float:
    """
    Metabolic & Organ Health Score (MOHS).
    Evaluates thyroid, glucose/hba1c, liver, and kidneys.
    """
    # TSH
    tsh_spec = get_tsh_spec(patient.sex, patient.age)
    tsh_score = gaussian_penalty_score(patient.thyroid.tsh, tsh_spec)

    # HbA1c
    hba1c_spec = REFERENCE_SPECS_SHARED["hba1c"]
    hba1c_score = gaussian_penalty_score(patient.glucose.hba1c, hba1c_spec)

    # LFT (SGPT)
    sgpt_spec = ReferenceSpec(lower=5.0, upper=40.0, optimum=20.0, adverse_side="high", asymmetry_factor=1.5)
    sgpt_score = gaussian_penalty_score(patient.liver.sgpt_alt, sgpt_spec)

    # KFT (eGFR)
    egfr_spec = REFERENCE_SPECS_SHARED["egfr"]
    egfr_score = gaussian_penalty_score(patient.kidneys.egfr, egfr_spec)

    mohs = (0.30 * tsh_score) + (0.30 * hba1c_score) + (0.20 * sgpt_score) + (0.20 * egfr_score)
    return round(max(0.0, min(100.0, mohs)), 2)
