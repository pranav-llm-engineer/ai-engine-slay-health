from app.schemas.pathology_input import PathologyInput
from app.scoring.gps import gaussian_penalty_score, ReferenceSpec
from app.scoring.reference_ranges import get_ldl_spec

def compute_blri(patient: PathologyInput) -> float:
    """
    Biochemical Lifestyle Risk Index (BLRI).
    """
    # LDL
    ldl_spec = get_ldl_spec(patient.sex, patient.age)
    ldl_score = gaussian_penalty_score(patient.lipids.ldl, ldl_spec)

    # Triglycerides
    tg_spec = ReferenceSpec(lower=40.0, upper=150.0, optimum=90.0, adverse_side="high", asymmetry_factor=1.5)
    tg_score = gaussian_penalty_score(patient.lipids.triglycerides, tg_spec)

    # Fasting Glucose
    fg_spec = ReferenceSpec(lower=70.0, upper=100.0, optimum=85.0, adverse_side="high", asymmetry_factor=1.5)
    fg_score = gaussian_penalty_score(patient.glucose.fasting_glucose, fg_spec)

    blri = (0.40 * ldl_score) + (0.30 * tg_score) + (0.30 * fg_score)
    return round(max(0.0, min(100.0, blri)), 2)
